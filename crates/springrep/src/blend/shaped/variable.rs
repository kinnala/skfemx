//! A round of circular section and a chamfer, each varying linearly along a straight edge between
//! two planes, built as the region between the edge and the ruled surface between its two end
//! curves.
//!
//! In the plane square to the edge the faces are two rays from the edge's corner, along `m₀` and
//! `m₁`, `θ` apart. The round's section there is the circle of radius `r` tangent to both rays,
//! its centre `r / sin(θ/2)` out along their bisector and its contacts `r·cot(θ/2)` out along
//! each; the chamfer's is the line from `a` along one ray to `b` along the other. Each of these
//! is a fixed figure scaled (the round) or stretched along the rays (the chamfer) by sizes linear
//! in the distance along the edge, so the point at a fixed angle on the arc, or a fixed fraction
//! along the line, moves on a straight line from one end section to the other. The surface they
//! sweep is therefore exactly the ruled surface between the end sections: for the round an
//! oblique circular cone, every section square to the edge a circle; for the chamfer a plane where
//! `a` and `b` keep their ratio and a hyperbolic paraboloid otherwise. The blend ends on the plane
//! of the faces at each end of the edge, square to it or not, where each of those lines crosses
//! it. The tool, the region between the edge and the surface between those planes, is sewn from
//! its faces exactly, and taken from a convex edge and added to a concave one.

use super::{ends, fit, named_made, plane_of};
use crate::{
    boolean,
    ctx::Ctx,
    error::{Error, Result},
    geom::{Curve, NurbsCurve, NurbsSurface, Plane, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    sew::{Piece, Span, sew},
    tol,
    topo::{Brep, EdgeId, FaceId, VertexId},
};

/// A straight edge between two planes, its ends ordered from the one nearest a given point.
struct Edge {
    e: EdgeId,
    /// The ends, and their vertices.
    p: [Point3; 2],
    v: [VertexId; 2],
    /// The unit direction from `p[0]` to `p[1]`.
    d: Vec3,
    /// The two faces, their outward normals, and each one's direction away from the edge into it.
    faces: [FaceId; 2],
    n: [Vec3; 2],
    m: [Vec3; 2],
    /// The angle between the `m`s: the material's at a convex edge, the groove's at a concave one.
    theta: f64,
    convex: bool,
}

/// The straight edge `e` of `s` between two planes, ordered from its end nearest `from`.
fn edge_of(s: &Brep, e: EdgeId, from: Point3) -> Result<Edge> {
    let x = s.edge(e);
    let Some(Curve::Line(_)) = &x.curve else {
        return Err(Error::Unsupported(
            "a variable blend on an edge that is not straight".into(),
        ));
    };
    let (a, b) = (s.vertex(x.start).point, s.vertex(x.end).point);
    let len = a.dist(b);
    let along = (b - a)
        .unit()
        .ok_or_else(|| Error::InvalidInput("a blended edge has no length".into()))?;
    let uses: Vec<_> = s.coedge_ids().filter(|&c| s.coedge(c).edge == e).collect();
    let [c0, c1] = uses[..] else {
        return Err(Error::InvalidInput(
            "a blended edge lies between two faces".into(),
        ));
    };
    let faces = [s.coedge_face(c0), s.coedge_face(c1)];
    if faces[0] == faces[1] {
        return Err(Error::InvalidInput(
            "a blended edge lies between two faces".into(),
        ));
    }
    let mut n = [Vec3::ZERO; 2];
    let mut m = [Vec3::ZERO; 2];
    for (k, &c) in [c0, c1].iter().enumerate() {
        n[k] = plane_of(s, faces[k])?.1;
        // A loop has its face on its left seen from outside: `n × t` points into the face.
        let t = if s.coedge(c).reversed { -along } else { along };
        m[k] = n[k].cross(t);
    }
    let theta = m[0].dot(m[1]).clamp(-1.0, 1.0).acos();
    if !(theta > tol::ANGULAR && theta < std::f64::consts::PI - tol::ANGULAR) {
        return Err(Error::InvalidInput(
            "a blended edge between faces that do not meet at an angle".into(),
        ));
    }
    let (mut p, mut v) = ([a, b], [x.start, x.end]);
    if b.dist(from) < a.dist(from) {
        p.swap(0, 1);
        v.swap(0, 1);
    }
    Ok(Edge {
        e,
        p,
        v,
        d: (p[1] - p[0]) * (1.0 / len),
        faces,
        n,
        m,
        theta,
        // Convex where each face runs away from the edge to the inside of the other.
        convex: m[0].dot(n[1]) < 0.0,
    })
}

/// Whether the straight edge `e` of `s` between two planes is convex.
pub(super) fn convex(s: &Brep, e: EdgeId) -> Result<bool> {
    let x = s.edge(e);
    Ok(edge_of(s, e, s.vertex(x.start).point)?.convex)
}

/// Where the blend ends at an end of its edge: the plane its tool is cut back to, as a point on it
/// and its unit normal toward the edge, and the faces beyond the edge's end, which lie on it.
struct Stop {
    at: Point3,
    n: Vec3,
    beyond: Vec<FaceId>,
}

/// Where `ed` ends at its end `j`: on the plane of the faces there other than its two, square to
/// the edge or not ([`ends::end_plane`]).
fn stop(s: &Brep, ed: &Edge, j: usize) -> Result<Stop> {
    let mid = ed.p[0] + (ed.p[1] - ed.p[0]) * 0.5;
    let (at, n, beyond) = ends::end_plane(s, ed.v[j], ed.faces, mid)?;
    Ok(Stop { at, n, beyond })
}

/// Whether no edge of face `f` that `skip` lets through comes within the tolerance of the convex
/// hull of `pts`, which lie on `f`'s plane. Each edge is tested against the hull's sides, moved out
/// by the tolerance, exactly whatever kind of curve it is ([`fit::meets`]).
fn clear(s: &Brep, f: FaceId, pts: &[Point3], skip: &dyn Fn(EdgeId) -> bool) -> Result<bool> {
    let (_, n) = plane_of(s, f)?;
    let frame = Frame::from_axis(pts[0], n)?;
    let flat: Vec<Vec2> = pts
        .iter()
        .map(|&p| {
            let l = frame.to_local(p);
            Vec2::new(l.x, l.y)
        })
        .collect();
    let sides: Vec<(Point3, Vec3)> = outline(&flat, 10.0 * tol::LINEAR)
        .into_iter()
        .map(|(o, m)| {
            (
                frame.at(o.x, o.y),
                frame.dir_to_world(Vec3::new(m.x, m.y, 0.0)),
            )
        })
        .collect();
    for &lp in &s.face(f).loops {
        for &c in &s.lp(lp).coedges {
            let e = s.coedge(c).edge;
            if skip(e) {
                continue;
            }
            let x = s.edge(e);
            let Some(curve) = &x.curve else {
                continue;
            };
            if fit::meets(curve, x.range.0, x.range.1, &sides) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The sides of the convex hull of `pts` moved out by `eps`, each a point on it and its outward
/// unit normal; at each corner a side square to the corner's bisector, `eps` out, caps the two
/// moved sides, so the region is nowhere much more than `eps` from the hull. A hull of one point
/// is the square about it, and of two the slot about the segment between them.
fn outline(pts: &[Vec2], eps: f64) -> Vec<(Vec2, Vec2)> {
    let hull = hull(pts);
    match hull[..] {
        [] => Vec::new(),
        [p] => [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)]
            .into_iter()
            .flat_map(|u| [(p + u * eps, u), (p - u * eps, -u)])
            .collect(),
        [a, b] => {
            let u = (b - a) * (1.0 / (b - a).norm());
            let w = Vec2::new(-u.y, u.x);
            vec![
                (a - u * eps, -u),
                (b + u * eps, u),
                (a + w * eps, w),
                (a - w * eps, -w),
            ]
        }
        _ => {
            let k = hull.len();
            // Counter-clockwise, a side's outward normal is its direction turned clockwise.
            let normal = |i: usize| {
                let d = hull[(i + 1) % k] - hull[i];
                Vec2::new(d.y, -d.x) * (1.0 / d.norm())
            };
            let mut out = Vec::new();
            for (i, &p) in hull.iter().enumerate() {
                let m = normal(i);
                out.push((p + m * eps, m));
                let bis = normal((i + k - 1) % k) + m;
                let bis = bis * (1.0 / bis.norm());
                out.push((p + bis * eps, bis));
            }
            out
        }
    }
}

/// The convex hull of `pts`, counter-clockwise, by Andrew's monotone chain (A. M. Andrew, "Another
/// efficient algorithm for convex hulls in two dimensions", Information Processing Letters 9,
/// 1979). A point within the tolerance of the line through its neighbours on the hull, or of the
/// point before it, is left out, so a hull thinner than the tolerance is the segment it lies on.
fn hull(pts: &[Vec2]) -> Vec<Vec2> {
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup_by(|a, b| a.dist(*b) <= tol::LINEAR);
    if p.len() < 3 {
        if p.len() == 2 && p[0].dist(p[1]) <= tol::LINEAR {
            p.pop();
        }
        return p;
    }
    // Whether `b` turns left from `o → a` by more than the tolerance across.
    let left = |o: Vec2, a: Vec2, b: Vec2| (a - o).cross(b - o) > tol::LINEAR * (b - o).norm();
    let mut out: Vec<Vec2> = Vec::new();
    for pass in [&p[..], &p.iter().rev().copied().collect::<Vec<_>>()[..]] {
        let start = out.len();
        for &q in pass {
            while out.len() >= start + 2 && !left(out[out.len() - 2], out[out.len() - 1], q) {
                out.pop();
            }
            out.push(q);
        }
        out.pop();
    }
    out.dedup_by(|a, b| a.dist(*b) <= tol::LINEAR);
    if out.len() > 1 && out[0].dist(out[out.len() - 1]) <= tol::LINEAR {
        out.pop();
    }
    out
}

/// The blend's section at a point of its edge: the distances out along each face to its contacts,
/// and for a round its radius.
#[derive(Clone, Copy, Debug)]
struct End {
    out: [f64; 2],
    radius: Option<f64>,
}

impl End {
    /// The section `t` along an edge `len` long whose sections at its ends are `ends`: each size
    /// runs evenly with length, on past either end too. A size within the tolerance of 0 is 0.
    fn along(ends: [End; 2], len: f64, t: f64) -> End {
        let f = t / len;
        let mix = |a: f64, b: f64| {
            let x = a + (b - a) * f;
            if x.abs() <= tol::LINEAR { 0.0 } else { x }
        };
        End {
            out: [
                mix(ends[0].out[0], ends[1].out[0]),
                mix(ends[0].out[1], ends[1].out[1]),
            ],
            radius: ends[0].radius.zip(ends[1].radius).map(|(a, b)| mix(a, b)),
        }
    }
}

/// An end of the blend surface on the plane its edge ends on there: a rational quadratic from the
/// contact on the first face to that on the second, its control points and weights.
type Conic = ([Point3; 3], [f64; 3]);

/// `s` with the edge `ed` blended by the ruled surface between the sections `ends` at its two
/// vertices, checked first to lie on its faces: the region between the edge and that surface is
/// taken from a convex edge and added to a concave one, its faces under `made`.
///
/// Each section point moves on a straight line along the edge, its sizes running evenly with
/// length on past either end, so the blend ends exactly where those lines cross the plane it ends
/// on, square to the edge or not. On each face it takes the strip between the edge, its contact
/// line, and the lines where the end planes cross the face; on each end plane the region between
/// the vertex, the contacts there and the curve the blend surface crosses it in. That curve is a
/// rational quadratic from one contact to the other. The round's section is a fixed figure scaled
/// about the corner, so carrying it along its lines onto a plane is a projective map, which takes
/// the arc's rational quadratic (control points the contacts and the corner, middle weight
/// `sin(θ/2)`) to one whose control points are their images and whose weights are theirs times the
/// rate at which the line through each leaves the plane. The chamfer's bevel is ruled between its
/// contact lines; where each of its lines crosses the plane is a ratio of linear functions of the
/// fraction along the section, so the curve has weights the rates at its ends and their mean, and
/// its middle control point follows from its middle. Those rates keep one sign, which is checked,
/// so each curve lies in the triangle of its control points (Farin, "Curves and Surfaces for CAGD",
/// rational quadratic conics). The tool is sewn from these faces exactly, with no cut made.
fn blended(ctx: &Ctx, s: &Brep, ed: &Edge, ends: [End; 2], made: &str) -> Result<Brep> {
    let len = ed.p[0].dist(ed.p[1]);
    let size = |t: f64| End::along(ends, len, t);
    let rate = [0, 1].map(|k| (ends[1].out[k] - ends[0].out[k]) / len);
    let stops = [stop(s, ed, 0)?, stop(s, ed, 1)?];
    // Where each contact line (0 and 1), and the line midway between the contacts (2), crosses
    // each end's plane: the length along the edge there, the point, and the rate at which the
    // line runs out of the solid through the plane.
    let mut cross = [[(0.0, ed.p[0], 0.0); 3]; 2];
    for (j, st) in stops.iter().enumerate() {
        let tj = if j == 0 { 0.0 } else { len };
        for (k, at) in cross[j].iter_mut().enumerate() {
            let lift = |w: [f64; 2]| match k {
                0 | 1 => ed.m[k] * w[k],
                _ => (ed.m[0] * w[0] + ed.m[1] * w[1]) * 0.5,
            };
            let point = |t: f64| ed.p[0] + ed.d * t + lift(size(t).out);
            let leave = (ed.d + lift(rate)).dot(st.n);
            let out = if j == 0 { leave } else { -leave };
            if out.is_nan() || out <= tol::ANGULAR {
                return Err(Error::InvalidInput(
                    "a variable blend whose contact line does not run out through the face it \
                     ends on"
                        .into(),
                ));
            }
            let t = tj - (point(tj) - st.at).dot(st.n) / leave;
            *at = (t, point(t), out);
        }
    }
    for (j, row) in cross.iter().enumerate() {
        for &(t, x, _) in &row[..2] {
            if size(t).out.iter().any(|&w| w < 0.0) {
                return Err(Error::InvalidInput(
                    "a variable blend whose size falls to 0 before it reaches the face it ends on"
                        .into(),
                ));
            }
            let other = &stops[1 - j];
            if (x - other.at).dot(other.n) < -tol::LINEAR {
                return Err(Error::InvalidInput(
                    "a variable blend whose contact line leaves its face past its other end".into(),
                ));
            }
        }
    }
    let conics: [Conic; 2] = [0, 1].map(|j| {
        let [(_, x0, w0), (_, x1, w1), (_, mid, _)] = cross[j];
        match ends[0].radius {
            Some(_) => {
                let corner = (ed.theta / 2.0).sin() * ed.d.dot(stops[j].n).abs();
                ([x0, ed.p[j], x1], [w0, corner, w1])
            }
            None => {
                // The middle control point, from the curve's middle and its two ends.
                let at = stops[j].at;
                let q =
                    at + (mid - at) * 2.0 - ((x0 - at) * w0 + (x1 - at) * w1) * (1.0 / (w0 + w1));
                ([x0, q, x1], [w0, 0.5 * (w0 + w1), w1])
            }
        }
    });
    let line_on = |y: EdgeId, at: Point3, n: Vec3| {
        let x = s.edge(y);
        matches!(x.curve, Some(Curve::Line(_)))
            && [x.start, x.end]
                .iter()
                .all(|&w| (s.vertex(w).point - at).dot(n).abs() <= tol::LINEAR)
    };
    let from = |y: EdgeId, j: usize| s.edge(y).start == ed.v[j] || s.edge(y).end == ed.v[j];
    // Each face's strip, bounded by the edge and the lines along the end planes from its ends.
    for (k, &face) in ed.faces.iter().enumerate() {
        let strip = [ed.p[0], ed.p[1], cross[1][k].1, cross[0][k].1];
        let skip = |y: EdgeId| {
            y == ed.e || (0..2).any(|j| from(y, j) && line_on(y, stops[j].at, stops[j].n))
        };
        if !clear(s, face, &strip, &skip)? {
            return Err(Error::InvalidInput(
                "a variable blend whose contact lines leave its faces".into(),
            ));
        }
    }
    // Each end's region, within the vertex and its curve's control points, on the faces beyond
    // the end, bounded by the lines along the edge's faces from its vertex; edges between those
    // faces, which lie on one plane, part nothing.
    for (j, st) in stops.iter().enumerate() {
        let [x0, q, x1] = conics[j].0;
        let region = [ed.p[j], x0, q, x1];
        if region.iter().all(|p| p.dist(ed.p[j]) <= tol::LINEAR) {
            continue;
        }
        let skip = |y: EdgeId| {
            (from(y, j) && (0..2).any(|k| line_on(y, ed.p[0], ed.n[k])))
                || s.coedge_ids()
                    .filter(|&c| s.coedge(c).edge == y)
                    .all(|c| st.beyond.contains(&s.coedge_face(c)))
        };
        for &f in &st.beyond {
            if !clear(s, f, &region, &skip)? {
                return Err(Error::InvalidInput(
                    "a variable blend whose end section leaves the face it ends on".into(),
                ));
            }
        }
    }
    let tool = tool(ed, &stops, &conics, ["face0", "face1"], made)?;
    if ed.convex {
        boolean::twins::difference_in(ctx, s, &tool)
    } else {
        boolean::twins::union_in(ctx, s, &tool)
    }
}

/// The region between the edge `ed` and its blend surface, from the plane it ends on at one end to
/// that at the other, sewn from its faces: each face's strip, each end's region on its plane
/// between the vertex, the contacts there and the curve `conics[j]` (none where that is a point,
/// or a line along a face), and the blend surface ruled between the two curves. That surface joins
/// their weighted control points, so each of its lines joins the two points where one line of the
/// blend crosses the end planes, and it is the blend surface exactly: an apex where both curves'
/// points are one, and a line where one is a line along a face.
fn tool(
    ed: &Edge,
    stops: &[Stop; 2],
    conics: &[Conic; 2],
    sides: [&str; 2],
    made: &str,
) -> Result<Brep> {
    let flat = |at: Point3, n: Vec3, spans: Vec<Span>, name: &str| -> Result<Piece> {
        Ok(Piece::bounded(
            Surface::Plane(Plane {
                frame: Frame::from_axis(at, n)?,
            }),
            vec![spans],
            name,
        ))
    };
    let lines = |ring: &[Point3]| -> Result<Vec<Span>> {
        let mut ring = ring.to_vec();
        ring.dedup_by(|a, b| a.dist(*b) <= tol::LINEAR);
        if ring.len() > 1 && ring[0].dist(ring[ring.len() - 1]) <= tol::LINEAR {
            ring.pop();
        }
        (0..ring.len())
            .map(|i| Span::line(ring[i], ring[(i + 1) % ring.len()]))
            .collect()
    };
    let curve = |c: &Conic| {
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            c.0.to_vec(),
            Some(c.1.to_vec()),
        )
    };
    let mut pieces = Vec::new();
    for (k, side) in sides.into_iter().enumerate() {
        let strip = [ed.p[0], ed.p[1], conics[1].0[2 * k], conics[0].0[2 * k]];
        pieces.push(flat(ed.p[0], ed.n[k], lines(&strip)?, side)?);
    }
    for (j, (c, st)) in conics.iter().zip(stops).enumerate() {
        let [x0, q, x1] = c.0;
        let frame = Frame::from_axis(ed.p[j], st.n)?;
        let flat_pts: Vec<Vec2> = [ed.p[j], x0, q, x1]
            .iter()
            .map(|&p| {
                let l = frame.to_local(p);
                Vec2::new(l.x, l.y)
            })
            .collect();
        if hull(&flat_pts).len() < 3 {
            continue;
        }
        let mut spans = Vec::new();
        if ed.p[j].dist(x0) > tol::LINEAR {
            spans.push(Span::line(ed.p[j], x0)?);
        }
        spans.push(Span::new(Curve::Nurbs(Box::new(curve(c)?)), 0.0, 1.0));
        if x1.dist(ed.p[j]) > tol::LINEAR {
            spans.push(Span::line(x1, ed.p[j])?);
        }
        pieces.push(flat(ed.p[j], st.n, spans, &format!("end{j}"))?);
    }
    let net = |i: usize, j: usize| (conics[j].0[i], conics[j].1[i]);
    let (ctrl, weights): (Vec<Point3>, Vec<f64>) =
        (0..3).flat_map(|i| (0..2).map(move |j| net(i, j))).unzip();
    let surface = NurbsSurface::new(
        (2, 1),
        (vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![0.0, 0.0, 1.0, 1.0]),
        (3, 2),
        ctrl,
        Some(weights),
    )?;
    pieces.push(Piece::whole(surface, "blend")?);
    sew(&pieces, tol::LINEAR, made)
}

pub(in crate::blend) fn square_ends(s: &Brep, e: EdgeId) -> Result<()> {
    let ed = edge_of(s, e, s.vertex(s.edge(e).start).point)?;
    for j in 0..2 {
        if stop(s, &ed, j)?.n.cross(ed.d).norm() > tol::ANGULAR {
            return Err(Error::Unsupported(
                "a piecewise round with oblique ends".into(),
            ));
        }
    }
    Ok(())
}

/// An interval between two square sections. Its ends may be stations inside
/// one edge, so the section planes come from the edge, not adjacent faces.
pub(in crate::blend) fn tapered(
    s: &Brep,
    pk: &crate::blend::Picked,
    r: [f64; 2],
    feature: &str,
) -> Result<Brep> {
    let ed = edge_of(s, pk.edge, s.vertex(s.edge(pk.edge).start).point)?;
    let half = ed.theta / 2.;
    let ends = [0, 1].map(|j| Stop {
        at: ed.p[j],
        n: if j == 0 { ed.d } else { -ed.d },
        beyond: vec![],
    });
    let arcs = [0, 1].map(|j| {
        let p = ed.p[j];
        let [a, b] = ed.m.map(|m| p + m * (r[j] / half.tan()));
        ([a, p, b], [1., half.sin(), 1.])
    });
    // Check the actual contacts, not the maximum radius along the whole
    // edge: a high station may still fit beneath a sloping rim.
    for (k, face) in ed.faces.into_iter().enumerate() {
        let domain = boolean::face_domain(s, face);
        if arcs
            .iter()
            .any(|(p, _)| domain.locate(p[2 * k]) == boolean::domain::Where::Outside)
        {
            return Err(Error::InvalidInput(
                "a fillet station whose contact leaves its face".into(),
            ));
        }
    }
    let mut sides = crate::blend::SIDES;
    if pk.faces != ed.faces {
        sides.reverse();
    }
    tool(&ed, &ends, &arcs, sides, feature)
}

/// `s` with the straight edge `e` between two planes rounded by a circular section square to the
/// edge, whose radius runs evenly with length along it from `r_from` at the end nearest `from` to
/// `r_to` at the other. Each section is the circle tangent to both planes in the plane square to
/// the edge; together they sweep an oblique circular cone, the ruled surface between the two end
/// arcs. This is not the envelope of a rolling ball ([`fillet_variable`](super::fillet_variable)):
/// where the radius varies, the two differ. A convex edge loses the material between the edge and
/// that surface, and a concave edge gains it. One radius may be 0: the round then ends in a point
/// at that end's vertex. The round's faces are `<feature>.round`.
///
/// At each end the round ends on the plane of the faces there other than the edge's two, square
/// to the edge or not, along the curve where the round's lines cross it: the radii are those of
/// the sections through the edge's vertices, and run on evenly past them. The faces beyond an end
/// may be several where they lie on one plane; faces that are not one plane, or a face that is not
/// flat, are refused. So is a round whose contact lines leave either face or the face it ends on,
/// or do not run out through it, whose radius falls to 0 before it reaches an end's plane, a
/// negative radius, or two zero radii. The faces' edges may be curves of any kind.
///
/// On any other edge, each section is the circle tangent to both faces' traces in the plane
/// square to the edge, swept along it and fitted within a tenth of the linear tolerance. There a
/// closed edge, a radius of 0 and a round whose sections fold back past the edge's centre of
/// curvature are refused.
pub fn fillet_variable_section(
    s: &Brep,
    e: EdgeId,
    from: Point3,
    r_from: f64,
    r_to: f64,
    feature: &str,
) -> Result<Brep> {
    crate::blend::twins::fillet_variable_section(&Ctx::NONE, s, e, from, r_from, r_to, feature)
}

/// [`fillet_variable_section`] under `ctx`.
pub(in crate::blend) fn fillet_variable_section_in(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    r_from: f64,
    r_to: f64,
    feature: &str,
) -> Result<Brep> {
    Ok(named_made(
        fillet_variable_section_raw(ctx, s, e, from, r_from, r_to)?,
        feature,
    ))
}

/// `s` with the straight edge `e` between two planes chamfered at distances that run evenly with
/// length along it. On face `first`, one of the two faces `e` lies between, the distance is
/// `on_first[0]` at the end nearest `from` and `on_first[1]` at the other end; on the other face
/// it is `on_other[0]` and `on_other[1]`. The bevel is the ruled surface between its two end
/// lines: a plane where the distances keep a constant ratio, and otherwise a hyperbolic
/// paraboloid. A convex edge loses material and a concave edge gains it. The bevel's faces are
/// `<feature>.bevel`. One distance may be 0 at an end: the bevel's section there is the line from
/// the corner, whether the edge is convex or concave.
///
/// The bevel ends on the faces at each end as [`fillet_variable_section`] does, and is refused
/// where that is, or where its distances fall to 0 before it reaches an end's plane. A distance
/// below 0, an end with both distances 0, or a face with both its distances 0 is refused.
///
/// On any other edge, each distance is the straight distance from the edge in the plane square to
/// it, the bevel swept and fitted likewise. There a closed edge, a distance of 0 and a bevel whose
/// sections fold back past the edge's centre of curvature are refused.
pub fn chamfer_variable(
    s: &Brep,
    e: EdgeId,
    from: Point3,
    first: FaceId,
    on_first: [f64; 2],
    on_other: [f64; 2],
    feature: &str,
) -> Result<Brep> {
    crate::blend::twins::chamfer_variable(
        &Ctx::NONE,
        s,
        e,
        from,
        first,
        on_first,
        on_other,
        feature,
    )
}

/// [`chamfer_variable`] under `ctx`.
#[allow(clippy::too_many_arguments)]
pub(in crate::blend) fn chamfer_variable_in(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    first: FaceId,
    on_first: [f64; 2],
    on_other: [f64; 2],
    feature: &str,
) -> Result<Brep> {
    Ok(named_made(
        chamfer_variable_raw(ctx, s, e, from, first, on_first, on_other)?,
        feature,
    ))
}

fn fillet_variable_section_raw(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    r_from: f64,
    r_to: f64,
) -> Result<Brep> {
    if !matches!(s.edge(e).curve, Some(Curve::Line(_))) {
        let radius = [r_from, r_to];
        return crate::blend::rolling::round_section_along(ctx, s, e, from, radius, "\u{1}vround");
    }
    if !(r_from.is_finite() && r_to.is_finite() && r_from >= 0.0 && r_to >= 0.0) {
        return Err(Error::InvalidInput(
            "a round's radii must not be negative".into(),
        ));
    }
    if r_from.max(r_to) <= tol::LINEAR {
        return Err(Error::InvalidInput(
            "a round's radii may not both be 0".into(),
        ));
    }
    let ed = edge_of(s, e, from)?;
    let cot = 1.0 / (ed.theta / 2.0).tan();
    let end = |r: f64| {
        let r = if r <= tol::LINEAR { 0.0 } else { r };
        End {
            out: [r * cot; 2],
            radius: Some(r),
        }
    };
    blended(ctx, s, &ed, [end(r_from), end(r_to)], "\u{1}vround")
}

fn chamfer_variable_raw(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    first: FaceId,
    on_first: [f64; 2],
    on_other: [f64; 2],
) -> Result<Brep> {
    if !matches!(s.edge(e).curve, Some(Curve::Line(_))) {
        let (a, b) = (on_first, on_other);
        return crate::blend::rolling::chamfer_along(ctx, s, e, from, first, a, b, "\u{1}cha");
    }
    let all = [on_first[0], on_first[1], on_other[0], on_other[1]];
    if !all.iter().all(|&x| x.is_finite() && x >= 0.0) {
        return Err(Error::InvalidInput(
            "a chamfer's distances must not be negative".into(),
        ));
    }
    let ed = edge_of(s, e, from)?;
    let k = if ed.faces[0] == first {
        0
    } else if ed.faces[1] == first {
        1
    } else {
        return Err(Error::InvalidInput(
            "the face a chamfer's first distances lie on must be one of the edge's".into(),
        ));
    };
    let snap = |x: f64| if x <= tol::LINEAR { 0.0 } else { x };
    let mut ends = [End {
        out: [0.0; 2],
        radius: None,
    }; 2];
    for (j, end) in ends.iter_mut().enumerate() {
        end.out[k] = snap(on_first[j]);
        end.out[1 - k] = snap(on_other[j]);
        if end.out == [0.0, 0.0] {
            return Err(Error::InvalidInput(
                "a chamfer's distances may not both be 0 at an end".into(),
            ));
        }
    }
    if (0..2).any(|f| ends[0].out[f] == 0.0 && ends[1].out[f] == 0.0) {
        return Err(Error::InvalidInput(
            "a chamfer's distances on a face may not both be 0".into(),
        ));
    }
    blended(ctx, s, &ed, ends, "\u{1}cha")
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::super::named;
    use super::*;
    use crate::{
        blend::{chamfer_variable, fillet_variable, fillet_variable_section},
        check::check,
        geom::{Plane, Surface},
        loft::{Section, loft_to_point},
        measure,
        profile::{Profile, ProfileLoop, Segment},
        sew::{Piece, Span, sew},
        sweep::extrude,
        topo::FaceName,
    };

    /// A prism on the polygon `pts`, `h` tall, its sides named `e0`, `e1`, … from the first edge.
    fn prism(pts: &[[f64; 2]], h: f64) -> Brep {
        let pts: Vec<Vec2> = pts.iter().map(|p| Vec2::new(p[0], p[1])).collect();
        let names: Vec<String> = (0..pts.len()).map(|i| format!("e{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        extrude(&Profile::polygon(&pts, &names), &Frame::WORLD, h, "p").unwrap()
    }

    /// A cube of side 10 at the origin; its sides `e0` (y = 0), `e1` (x = 10), `e2`, `e3`.
    fn cube() -> Brep {
        prism(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], 10.0)
    }

    /// A 20 × 20 square less its quarter 10 < x, y < 20, 10 tall: its inside edge is upright at
    /// (10, 10).
    fn l_block() -> Brep {
        prism(
            &[
                [0.0, 0.0],
                [20.0, 0.0],
                [20.0, 10.0],
                [10.0, 10.0],
                [10.0, 20.0],
                [0.0, 20.0],
            ],
            10.0,
        )
    }

    fn pt(p: [f64; 3]) -> Point3 {
        Point3::new(p[0], p[1], p[2])
    }

    /// The edge of `b` between `p` and `q`.
    fn edge(b: &Brep, p: [f64; 3], q: [f64; 3]) -> EdgeId {
        let (p, q) = (pt(p), pt(q));
        b.edge_ids()
            .find(|&e| {
                let x = b.edge(e);
                let (a, c) = (b.vertex(x.start).point, b.vertex(x.end).point);
                (a.dist(p) < 1e-9 && c.dist(q) < 1e-9) || (a.dist(q) < 1e-9 && c.dist(p) < 1e-9)
            })
            .unwrap()
    }

    fn face(b: &Brep, name: &str) -> FaceId {
        let n = FaceName::new("p", name);
        b.face_ids()
            .find(|&f| b.face(f).names.contains(&n))
            .unwrap()
    }

    /// Composite Simpson's rule on `n` (even) intervals. Its error is `(b − a)·h⁴·max|f⁗|/180`;
    /// the integrands here are smooth, their derivatives of order one, so at the `n` the tests
    /// use it is below 1e-13 of each integral, far beneath the 1e-12 the tests hold the kernel to.
    fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
        let h = (b - a) / n as f64;
        let inner: f64 = (1..n)
            .map(|i| f(a + h * i as f64) * if i % 2 == 1 { 4.0 } else { 2.0 })
            .sum();
        (f(a) + f(b) + inner) * h / 3.0
    }

    /// Holds `got` within 1e-12 of `want`, relatively, and prints the error.
    fn close(what: &str, got: f64, want: f64) {
        let err = (got - want).abs() / want.abs();
        eprintln!("{what}: {got} against {want}, relative error {err:.1e}");
        assert!(err < 1e-12, "{what}: {got} against {want}");
    }

    /// The section round's closed forms on an edge `len` long whose faces' rays are `theta` apart
    /// in the section, the radius running from `r0` to `r1`: the tool's volume, the area the two
    /// faces lose, the area of the tool's section at the two ends, and the round's area.
    ///
    /// In the section the region between the corner and the arc has area `r²·q`, with
    /// `q = cot(θ/2) − (π − θ)/2`. With `r` linear in `t ∈ [0, 1]`, `∫r² dt = (r0² + r0·r1 + r1²)/3`
    /// exactly, so the tool's volume is `len·q·(r0² + r0·r1 + r1²)/3`. The contacts are
    /// `w = r·cot(θ/2)` out along each face, so each face loses the trapezoid `len·(w0 + w1)/2`.
    ///
    /// The cone is `P(t, ψ) = p(t) + r(t)·(b/sin(θ/2) + u(ψ))`, `b` the bisector and `u(ψ)` the
    /// unit direction `ψ` from `−b` in the section, `ψ ∈ [−β, β]` with `β = (π − θ)/2`. With
    /// `k = r1 − r0`, `∂P/∂t = len·d + k·(b/sin(θ/2) + u)` and `∂P/∂ψ = r·u′`, so the area element
    /// is `r·√(len² + k²·(1 − cos ψ/sin(θ/2))²)`: `∫r dt = (r0 + r1)/2` times an integral over `ψ`
    /// that is elliptic, taken by Simpson's rule.
    fn round_forms(len: f64, theta: f64, r0: f64, r1: f64) -> [f64; 4] {
        let half = theta / 2.0;
        let q = 1.0 / half.tan() - (PI - theta) / 2.0;
        let volume = len * q * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
        let (w0, w1) = (r0 / half.tan(), r1 / half.tan());
        let faces = 2.0 * len * (w0 + w1) / 2.0;
        let ends = q * (r0 * r0 + r1 * r1);
        let (k, beta) = (r1 - r0, (PI - theta) / 2.0);
        let across = simpson(
            |psi| (len * len + k * k * (1.0 - psi.cos() / half.sin()).powi(2)).sqrt(),
            -beta,
            beta,
            2000,
        );
        [volume, faces, ends, (r0 + r1) / 2.0 * across]
    }

    #[test]
    fn a_circular_section_growing_along_a_cube_edge_differs_from_a_rolling_ball() {
        // The cube's upright edge at (10, 10) rounded from 1 at the bottom to 2 at the top.
        let b = cube();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let from = pt([10.0, 10.0, 0.0]);
        let out = fillet_variable_section(&b, e, from, 1.0, 2.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 1.0, 2.0);
        close("cube volume", measure::volume(&out), 1000.0 - vol);
        close(
            "cube area",
            measure::area(&out),
            600.0 - faces - ends + round,
        );
        let named = FaceName::new("v", "round");
        assert!(out.face_ids().any(|f| out.face(f).names.contains(&named)));
        // Halfway up, the section is the circle of radius 1.5 about (8.5, 8.5).
        for a in [0.1, 0.5, 0.9] {
            let at = pt([8.5 + 1.5 * a, 8.5 + 1.5 * (1.0 - a * a).sqrt(), 5.0]);
            assert!(measure::face_at(&out, at).is_some_and(|(_, d)| d < 1e-9));
        }

        // The rolling ball's envelope is a right circular cone about the line of its centres
        // (r, r, z), r = 1 + z/10, in the corner's axes x' = 10 − x, y' = 10 − y, its apex
        // (0, 0, −10) and `sin φ` its radius's growth along that line. Each plane square to the
        // edge cuts it in an ellipse tangent to both faces, `(x − c)ᵀS(x − c) = κ`, and the region
        // between the corner and the ellipse within the tangents from the corner is, mapped
        // affinely to the unit circle, `(κ/√det S)·(√(D² − 1) − acos(1/D))` with `D² = cᵀSc/κ`.
        // That is integrated along the edge by Simpson's rule.
        let ball = fillet_variable(&b, e, from, 1.0, 2.0, "v").unwrap();
        assert!(check(&ball).is_empty());
        let line = Vec3::new(0.1, 0.1, 1.0);
        let axis = line.unit().unwrap();
        let sin = 0.1 / line.norm();
        let cos2 = 1.0 - sin * sin;
        let section = |z: f64| {
            // cos²φ·|X − A|² − ((X − A)·a)² = 0 at X = (x, y, z), A = (0, 0, −10): S is
            // [[s11, s12], [s12, s11]], the linear term 2·bv·(x + y), the constant c0.
            let (al, ga, h) = (axis.x, axis.z, z + 10.0);
            let (s11, s12) = (cos2 - al * al, -al * al);
            let bv = -al * ga * h;
            let c0 = (cos2 - ga * ga) * h * h;
            // The centre (c, c) on the diagonal.
            let c = -bv / (s11 + s12);
            let csc = 2.0 * c * c * (s11 + s12);
            let kappa = csc - c0;
            let d2 = csc / kappa;
            kappa / (s11 * s11 - s12 * s12).sqrt() * ((d2 - 1.0).sqrt() - (1.0 / d2.sqrt()).acos())
        };
        let rolled = simpson(section, 0.0, 10.0, 2000);
        close(
            "rolling ball volume",
            measure::volume(&ball),
            1000.0 - rolled,
        );
        // The two definitions take away different volumes.
        eprintln!("the rolling ball takes {rolled}, the circular section {vol}");
        assert!((rolled - vol).abs() > 1e-3, "{rolled} {vol}");
    }

    #[test]
    fn a_circular_section_rounds_an_obtuse_edge_of_a_hexagonal_prism() {
        // A regular hexagon of side 10, 10 tall: its upright edge at (10, 0) has faces 120° apart,
        // rounded from 1 at the bottom to 4 at the top.
        let pts: Vec<[f64; 2]> = (0..6)
            .map(|k| {
                let a = k as f64 * PI / 3.0;
                [10.0 * a.cos(), 10.0 * a.sin()]
            })
            .collect();
        let b = prism(&pts, 10.0);
        let e = edge(&b, [10.0, 0.0, 0.0], [10.0, 0.0, 10.0]);
        let out = fillet_variable_section(&b, e, pt([10.0, 0.0, 0.0]), 1.0, 4.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let hex = 1.5 * 3f64.sqrt() * 100.0;
        let [vol, faces, ends, round] = round_forms(10.0, 2.0 * PI / 3.0, 1.0, 4.0);
        close("hexagon volume", measure::volume(&out), hex * 10.0 - vol);
        close(
            "hexagon area",
            measure::area(&out),
            2.0 * hex + 600.0 - faces - ends + round,
        );
    }

    #[test]
    fn a_circular_section_fills_the_inside_edge_of_an_l_block() {
        // The L-block's inside edge rounded from 1 at the bottom to 3 at the top, which adds the
        // material between the edge and the round.
        let b = l_block();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 1.0, 3.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 1.0, 3.0);
        close("L-block volume", measure::volume(&out), 3000.0 + vol);
        close(
            "L-block area",
            measure::area(&out),
            600.0 + 800.0 - faces + ends + round,
        );
        // From 3 at the bottom to a point at the top.
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 3.0, 0.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 3.0, 0.0);
        close(
            "pointed L-block volume",
            measure::volume(&out),
            3000.0 + vol,
        );
        close(
            "pointed L-block area",
            measure::area(&out),
            600.0 + 800.0 - faces + ends + round,
        );
        // The variable fillet that rolls a ball fills it too. Each ball stands in the plane square
        // to the edge, and between walls square to each other its feet lie in that plane, so its
        // section is the same quarter circle.
        let out = fillet_variable(&b, e, pt([10.0, 10.0, 0.0]), 1.0, 3.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 1.0, 3.0);
        close("rolled L-block volume", measure::volume(&out), 3000.0 + vol);
        close(
            "rolled L-block area",
            measure::area(&out),
            600.0 + 800.0 - faces + ends + round,
        );
    }

    #[test]
    fn a_convex_round_takes_nothing_past_its_blend() {
        // A C-shaped block, 10 tall: its lower jaw's face y = 4 lies 2 below the upper jaw's face
        // y = 6 across the gap. Its upright edge at (20, 4), rounded from 1.5 at the bottom to 2
        // at the top, must leave the upper jaw whole, however near.
        let c = prism(
            &[
                [0.0, 0.0],
                [20.0, 0.0],
                [20.0, 4.0],
                [4.0, 4.0],
                [4.0, 6.0],
                [20.0, 6.0],
                [20.0, 10.0],
                [0.0, 10.0],
            ],
            10.0,
        );
        let e = edge(&c, [20.0, 4.0, 0.0], [20.0, 4.0, 10.0]);
        let out = fillet_variable_section(&c, e, pt([20.0, 4.0, 0.0]), 1.5, 2.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        // The outline is 20 × 10 less the gap 16 × 2, 92 round.
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 1.5, 2.0);
        close("C-block volume", measure::volume(&out), 1680.0 - vol);
        close(
            "C-block area",
            measure::area(&out),
            2.0 * 168.0 + 920.0 - faces - ends + round,
        );
    }

    #[test]
    fn a_circular_section_shrinking_to_nought_ends_in_a_point_at_the_corner() {
        // The cube's upright edge at (10, 10) rounded from 2 at the bottom to 0 at the top corner.
        let b = cube();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 2.0, 0.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 2.0, 0.0);
        close("pointed volume", measure::volume(&out), 1000.0 - vol);
        close(
            "pointed area",
            measure::area(&out),
            600.0 - faces - ends + round,
        );
        // The top corner is still a vertex of the solid.
        let top = pt([10.0, 10.0, 10.0]);
        assert!(
            out.vertex_ids()
                .any(|v| out.vertex(v).point.dist(top) < 1e-9)
        );
    }

    /// The bevel's area on an edge 10 long between square faces, `a = 1 + 2t` out along one and
    /// `b = 2` along the other. The bevel `P(t, s) = (−(1 − s)·a, −s·b, 10t)` has
    /// `|∂P/∂t × ∂P/∂s| = √(100·(a² + b²) + (2·b·(1 − s))²)`; over `s` that is
    /// `¼∫₀⁴ √(K + q²) dq = ⅛·(4·√(K + 16) + K·asinh(4/√K))`, `K = 100·(a² + b²)`, exactly, and
    /// over `t` it is taken by Simpson's rule.
    fn bevel_area() -> f64 {
        simpson(
            |t| {
                let a = 1.0 + 2.0 * t;
                let k = 100.0 * (a * a + 4.0);
                (4.0 * (k + 16.0).sqrt() + k * (4.0 / k.sqrt()).asinh()) / 8.0
            },
            0.0,
            1.0,
            2000,
        )
    }

    #[test]
    fn a_variable_chamfer_takes_a_ruled_bevel_from_a_convex_edge_and_adds_one_to_a_concave() {
        // 1 to 3 on one face and 2 all along the other. The section is the triangle of legs a and
        // b, area ab/2, both linear in t ∈ [0, 1]: ∫ab dt = a0·b0/3 + (a0·b1 + a1·b0)/6 + a1·b1/3,
        // here 2/3 + 8/6 + 2 = 4, so the tool is 10·4/2 = 20.
        let tool = 20.0;
        let faces = 10.0 * (1.0 + 3.0) / 2.0 + 10.0 * (2.0 + 2.0) / 2.0;
        let ends = 0.5 * 1.0 * 2.0 + 0.5 * 3.0 * 2.0;
        let b = cube();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let first = face(&b, "e1");
        let from = pt([10.0, 10.0, 0.0]);
        let out = chamfer_variable(&b, e, from, first, [1.0, 3.0], [2.0, 2.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        close("chamfer volume", measure::volume(&out), 1000.0 - tool);
        close(
            "chamfer area",
            measure::area(&out),
            600.0 - faces - ends + bevel_area(),
        );
        let named = FaceName::new("c", "bevel");
        assert!(out.face_ids().any(|f| out.face(f).names.contains(&named)));
        // On face x = 10 the bevel's contact runs from (10, 9) at the bottom to (10, 7) at the top.
        for (z, y) in [(2.5, 8.5), (7.5, 7.5)] {
            let n = measure::normal_at(&out, pt([10.0, y - 0.25, z]), 1e-9).unwrap();
            assert!((n - Vec3::X).norm() < 1e-12, "{n:?}");
        }

        // The same at the L-block's inside edge, on its face x = 10 (side `e3`), adds the tool.
        let b = l_block();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let first = face(&b, "e3");
        let out = chamfer_variable(&b, e, from, first, [1.0, 3.0], [2.0, 2.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        close(
            "concave chamfer volume",
            measure::volume(&out),
            3000.0 + tool,
        );
        close(
            "concave chamfer area",
            measure::area(&out),
            1400.0 - faces + ends + bevel_area(),
        );
    }

    fn invalid<T: std::fmt::Debug>(r: Result<T>) {
        assert!(matches!(r, Err(Error::InvalidInput(_))), "{r:?}");
    }

    fn unsupported<T: std::fmt::Debug>(r: Result<T>) {
        assert!(matches!(r, Err(Error::Unsupported(_))), "{r:?}");
    }

    #[test]
    fn a_variable_section_blend_refuses_what_it_cannot_build() {
        let b = cube();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let from = pt([10.0, 10.0, 0.0]);
        let round = |b: &Brep, e, r0, r1| fillet_variable_section(b, e, from, r0, r1, "v");
        // Radii below 0, both 0, or not numbers.
        invalid(round(&b, e, -1.0, 2.0));
        invalid(round(&b, e, 0.0, 0.0));
        invalid(round(&b, e, f64::NAN, 2.0));
        // A round wider than its faces, at one end or all along.
        invalid(round(&b, e, 1.0, 12.0));
        invalid(round(&b, e, 10.0, 10.0));
        // A top leaning so steeply over the face x = 10 that the round's contact there, rising
        // 1/0.6 for each unit out, never reaches it: z = 10 + 2·(10 − x).
        let steep = cut_prism(&SQUARE, [30.0, -2.0, 0.0], [0.0, 0.0, 0.0]);
        let up = edge(&steep, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        invalid(round(&steep, up, 0.5, 6.5));
        // A chamfer whose distance on the face y = 10 falls from 1 to 0.2, 0 at z = 12.5, where
        // the top leaning over the face x = 10 takes the contact 2 out on it to z = 14:
        // z = 10 + 2·(10 − y).
        let steep = cut_prism(&SQUARE, [30.0, 0.0, -2.0], [0.0, 0.0, 0.0]);
        let up = edge(&steep, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let first = face(&steep, "e1");
        invalid(chamfer_variable(
            &steep,
            up,
            from,
            first,
            [2.0, 2.0],
            [1.0, 0.2],
            "c",
        ));
        // An edge ending on a face that is not flat: a block whose side x = 20 is a half cylinder,
        // its top edge along y = 0.
        let lp = ProfileLoop {
            segments: vec![
                named(
                    Segment::Line {
                        a: Vec2::new(0.0, 0.0),
                        b: Vec2::new(20.0, 0.0),
                    },
                    "e0",
                ),
                named(
                    Segment::Arc {
                        center: Vec2::new(20.0, 5.0),
                        radius: 5.0,
                        start: -PI / 2.0,
                        sweep: PI,
                    },
                    "e1",
                ),
                named(
                    Segment::Line {
                        a: Vec2::new(20.0, 10.0),
                        b: Vec2::new(0.0, 10.0),
                    },
                    "e2",
                ),
                named(
                    Segment::Line {
                        a: Vec2::new(0.0, 10.0),
                        b: Vec2::new(0.0, 0.0),
                    },
                    "e3",
                ),
            ],
        };
        let rod = extrude(&Profile { loops: vec![lp] }, &Frame::WORLD, 10.0, "p").unwrap();
        let rim = edge(&rod, [0.0, 0.0, 10.0], [20.0, 0.0, 10.0]);
        unsupported(fillet_variable_section(&rod, rim, from, 1.0, 2.0, "v"));
        // An edge ending where faces that are not one plane meet beyond it: a square pyramid's
        // lateral edge, which starts on its oblique base, at its apex.
        let pyramid = loft_to_point(
            &[Section::new(
                Profile::rect(Vec2::new(5.0, 5.0), 10.0, 10.0),
                Frame::WORLD,
            )],
            pt([5.0, 5.0, 10.0]),
            true,
            "p",
        )
        .unwrap();
        let lateral = edge(&pyramid, [10.0, 10.0, 0.0], [5.0, 5.0, 10.0]);
        unsupported(fillet_variable_section(
            &pyramid, lateral, from, 0.5, 0.2, "v",
        ));
        // A closed edge, which is not straight: its sizes have no end to start from.
        let disc = extrude(&Profile::circle(Vec2::ZERO, 5.0), &Frame::WORLD, 10.0, "p").unwrap();
        let rim = disc
            .edge_ids()
            .find(|&e| matches!(disc.edge(e).curve, Some(Curve::Circle(_))))
            .unwrap();
        unsupported(fillet_variable_section(&disc, rim, from, 1.0, 2.0, "v"));

        let chamfer = |b: &Brep, e, first, d0: [f64; 2], d1: [f64; 2]| {
            chamfer_variable(b, e, from, first, d0, d1, "c")
        };
        // A first face that is not the edge's, distances below 0 or both 0 at an end, and a bevel
        // wider than its face.
        invalid(chamfer(&b, e, face(&b, "e0"), [1.0, 2.0], [1.0, 2.0]));
        invalid(chamfer(&b, e, face(&b, "e1"), [-1.0, 2.0], [1.0, 2.0]));
        invalid(chamfer(&b, e, face(&b, "e1"), [0.0, 2.0], [0.0, 2.0]));
        // Both distances on a face 0: the bevel would lie on the other face.
        invalid(chamfer(&b, e, face(&b, "e1"), [0.0, 0.0], [1.0, 2.0]));
        invalid(chamfer(&b, e, face(&b, "e1"), [1.0, 11.0], [1.0, 2.0]));
        // One distance 0 at an end of a convex edge is a bevel whose contact meets the corner.
        let one = chamfer(&b, e, face(&b, "e1"), [0.0, 2.0], [1.0, 2.0]).unwrap();
        assert!(check(&one).is_empty(), "{:?}", check(&one));
    }

    /// The unit square's corners scaled by 10.
    const SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];

    /// The L-block's outline.
    const L: [[f64; 2]; 6] = [
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 10.0],
        [10.0, 10.0],
        [10.0, 20.0],
        [0.0, 20.0],
    ];

    /// The upright prism on `pts`, its sides named `e0`, `e1`, … from the first edge, between the
    /// planes `z = top[0] + top[1]·x + top[2]·y` above and `z = bottom[0] + bottom[1]·x +
    /// bottom[2]·y` below: a tall prism cut by the two half-spaces.
    fn cut_prism(pts: &[[f64; 2]], top: [f64; 3], bottom: [f64; 3]) -> Brep {
        let p: Vec<Vec2> = pts.iter().map(|p| Vec2::new(p[0], p[1])).collect();
        let names: Vec<String> = (0..pts.len()).map(|i| format!("e{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let below = Frame::new(pt([0.0, 0.0, -50.0]), Vec3::Z, Vec3::X).unwrap();
        let tall = extrude(&Profile::polygon(&p, &names), &below, 150.0, "p").unwrap();
        let under = boolean::half_space(
            &tall,
            pt([0.0, 0.0, top[0]]),
            Vec3::new(top[1], top[2], -1.0),
        )
        .unwrap();
        let over = boolean::half_space(
            &tall,
            pt([0.0, 0.0, bottom[0]]),
            Vec3::new(-bottom[1], -bottom[2], 1.0),
        )
        .unwrap();
        let out = boolean::intersection(&boolean::intersection(&tall, &under).unwrap(), &over);
        out.unwrap()
    }

    /// The volume and area of [`cut_prism`]'s prism. Its height `z_top − z_bottom` is linear, so
    /// the volume is the outline's area times the height at its centroid, a side's area its
    /// length times the height at its middle, and an end's area the outline's over the cosine of
    /// its slope.
    fn cut_prism_forms(pts: &[[f64; 2]], top: [f64; 3], bottom: [f64; 3]) -> (f64, f64) {
        let k = pts.len();
        let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
        for i in 0..k {
            let (p, q) = (pts[i], pts[(i + 1) % k]);
            let c = p[0] * q[1] - q[0] * p[1];
            a += c / 2.0;
            cx += (p[0] + q[0]) * c;
            cy += (p[1] + q[1]) * c;
        }
        let (cx, cy) = (cx / (6.0 * a), cy / (6.0 * a));
        let height = |x: f64, y: f64| {
            (top[0] + top[1] * x + top[2] * y) - (bottom[0] + bottom[1] * x + bottom[2] * y)
        };
        let sides: f64 = (0..k)
            .map(|i| {
                let (p, q) = (pts[i], pts[(i + 1) % k]);
                (q[0] - p[0]).hypot(q[1] - p[1]) * height((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
            })
            .sum();
        let slope = |g: [f64; 3]| (1.0 + g[1] * g[1] + g[2] * g[2]).sqrt();
        (a * height(cx, cy), sides + a * (slope(top) + slope(bottom)))
    }

    /// The area of the quadrilateral `pts` in a plane, by the shoelace formula.
    fn quad(pts: [[f64; 2]; 4]) -> f64 {
        (0..4)
            .map(|i| pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1])
            .sum::<f64>()
            .abs()
            / 2.0
    }

    /// The circular section's closed forms on an edge `len` long between faces at right angles,
    /// the radius running from `r0` to `r1`, ended on the planes `z = len + top[0]·u + top[1]·v`
    /// and `z = bottom[0]·u + bottom[1]·v`, `z` along the edge from its first end and `u`, `v` out
    /// along the two faces: the tool's volume, the strip each face loses, the region on each end
    /// plane (top, bottom), and the round's area.
    ///
    /// With `κ = (r1 − r0)/len`, the section at `z` is `r(z) = r0 + κz` times the unit section
    /// `S`, the region between the corner and the arc `A(ψ) = (1 + cos ψ, 1 + sin ψ)`,
    /// `ψ ∈ [π, 3π/2]`. Its point `a` lies between the planes for `r0/(1 − κ·g(a)) ≤ r ≤
    /// r1/(1 − κ·h(a))`, `h` and `g` the two planes' tilts at `a`, so with `dA = r²da` the volume
    /// is `∫_S (r³)/(3κ)` between those. On the fan `a = τA(ψ)`, `da = τ·|A × A′| dτ dψ` and
    /// `∫₀¹ τ/(1 − kτ)³ dτ = 1/(2(1 − k)²)`, leaving one smooth integral over `ψ`. An end's region
    /// is the fan out to `r/(1 − κ·tilt(A))·A`, of area `½∫ ρ²·|A × A′| dψ` seen along the edge.
    /// The cone `(r(z)·A(ψ), z)` has area element `r·√(1 + κ²(A × A′)²)`, and `∫r dz` is
    /// `r²/(2κ)` between the planes. Each strip is the quadrilateral from the edge to the
    /// contacts `r1/(1 − κ·top)` and `r0/(1 − κ·bottom)` out on the face. The integrals over `ψ`
    /// are taken by Simpson's rule.
    fn oblique_round(len: f64, r0: f64, r1: f64, top: [f64; 2], bottom: [f64; 2]) -> [f64; 6] {
        let k = (r1 - r0) / len;
        let across = |psi: f64| -(1.0 + psi.cos() + psi.sin());
        let tilt = |g: [f64; 2], psi: f64| g[0] * (1.0 + psi.cos()) + g[1] * (1.0 + psi.sin());
        let grow = |r: f64, g: [f64; 2], psi: f64| r / (1.0 - k * tilt(g, psi));
        let fan = |f: &dyn Fn(f64) -> f64| simpson(f, PI, 1.5 * PI, 2000);
        let volume = fan(&|psi| {
            across(psi) * (r1 * grow(r1, top, psi).powi(2) - r0 * grow(r0, bottom, psi).powi(2))
                / 2.0
        }) / (3.0 * k);
        let end = |r: f64, g: [f64; 2]| {
            fan(&|psi| across(psi) * grow(r, g, psi).powi(2)) / 2.0
                * (1.0 + g[0] * g[0] + g[1] * g[1]).sqrt()
        };
        let round = fan(&|psi| {
            (1.0 + (k * across(psi)).powi(2)).sqrt()
                * (grow(r1, top, psi).powi(2) - grow(r0, bottom, psi).powi(2))
        }) / (2.0 * k);
        let strip = |i: usize| {
            let (ut, ub) = (r1 / (1.0 - k * top[i]), r0 / (1.0 - k * bottom[i]));
            quad([
                [0.0, 0.0],
                [0.0, len],
                [ut, len + top[i] * ut],
                [ub, bottom[i] * ub],
            ])
        };
        [
            volume,
            strip(0),
            strip(1),
            end(r1, top),
            end(r0, bottom),
            round,
        ]
    }

    #[test]
    fn a_circular_section_ends_on_oblique_faces_at_both_ends() {
        // The cube's upright edge at (10, 10), its top and bottom tilted: in u = 10 − x and
        // v = 10 − y, z = 10 + 0.2u − 0.1v above and z = 0.15u + 0.25v below. Rounded from 1 at
        // the bottom to 2.5 at the top.
        let (top, bottom) = ([0.2, -0.1], [0.15, 0.25]);
        let world = |c: f64, g: [f64; 2]| [c + 10.0 * (g[0] + g[1]), -g[0], -g[1]];
        let (wt, wb) = (world(10.0, top), world(0.0, bottom));
        let b = cut_prism(&SQUARE, wt, wb);
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 1.0, 2.5, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let (vol, area) = cut_prism_forms(&SQUARE, wt, wb);
        let [tool, s0, s1, et, eb, round] = oblique_round(10.0, 1.0, 2.5, top, bottom);
        close("oblique cube volume", measure::volume(&out), vol - tool);
        close(
            "oblique cube area",
            measure::area(&out),
            area - s0 - s1 - et - eb + round,
        );
        // From a point at the bottom vertex, on its oblique face, to 2.5 at the top.
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 0.0, 2.5, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [tool, s0, s1, et, eb, round] = oblique_round(10.0, 0.0, 2.5, top, bottom);
        assert_eq!(eb, 0.0);
        close("pointed oblique volume", measure::volume(&out), vol - tool);
        close(
            "pointed oblique area",
            measure::area(&out),
            area - s0 - s1 - et + round,
        );

        // The L-block's inside edge, ended on z = 10 + 0.1u + 0.2v and z = −0.2u + 0.1v with
        // u = x − 10 and v = y − 10 out along its faces into the groove, filled from 2 at the
        // bottom to 1 at the top.
        let (top, bottom) = ([0.1, 0.2], [-0.2, 0.1]);
        let world = |c: f64, g: [f64; 2]| [c - 10.0 * (g[0] + g[1]), g[0], g[1]];
        let (wt, wb) = (world(10.0, top), world(0.0, bottom));
        let b = cut_prism(&L, wt, wb);
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let out = fillet_variable_section(&b, e, pt([10.0, 10.0, 0.0]), 2.0, 1.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let (vol, area) = cut_prism_forms(&L, wt, wb);
        let [tool, s0, s1, et, eb, round] = oblique_round(10.0, 2.0, 1.0, top, bottom);
        close("oblique L-block volume", measure::volume(&out), vol + tool);
        close(
            "oblique L-block area",
            measure::area(&out),
            area - s0 - s1 + et + eb + round,
        );
    }

    /// The variable chamfer's closed forms on an edge `len` long between faces at right angles,
    /// `a` running from `a[0]` to `a[1]` out along the face `u` and `b` along the face `v`, ended
    /// on the planes `z = len + top·u` and `z = bottom·u`: the tool's volume, the strips on the
    /// faces `u` and `v`, the regions on the top and bottom planes, and the bevel's area.
    ///
    /// The section at `z` is the triangle `(a(z)·p, b(z)·q)`, `p, q ≥ 0`, `p + q ≤ 1`, of area
    /// element `a·b`. Its point `p` lies between the planes from `z = bottom·a0·p/(1 −
    /// bottom·a′·p)` to `(len + top·a0·p)/(1 − top·a′·p)`, so the volume is
    /// `∫₀¹ (1 − p)·[Φ]dp`, `Φ` the cubic `∫a·b dz`. The bevel `((1 − λ)a, λb, z)` has area element
    /// `√Q(z)`, `Q = a² + b² + ((1 − λ)a′b + λab′)²` a quadratic in `z`, whose integral is in
    /// closed form; each end's region is `b·(1 − u/a)` across, with `z` on its plane. The
    /// integrals over `p`, `λ` and `u` are taken by Simpson's rule.
    fn oblique_chamfer(len: f64, a: [f64; 2], b: [f64; 2], top: f64, bottom: f64) -> [f64; 6] {
        let (ap, bp) = ((a[1] - a[0]) / len, (b[1] - b[0]) / len);
        let n = 2000;
        let phi = |z: f64| {
            a[0] * b[0] * z + (a[0] * bp + ap * b[0]) * z * z / 2.0 + ap * bp * z.powi(3) / 3.0
        };
        let at = |g: f64, c: f64, p: f64| (c + g * a[0] * p) / (1.0 - g * ap * p);
        let volume = simpson(
            |p| (1.0 - p) * (phi(at(top, len, p)) - phi(at(bottom, 0.0, p))),
            0.0,
            1.0,
            n,
        );
        let (ut, ub) = (a[1] / (1.0 - ap * top), a[0] / (1.0 - ap * bottom));
        let strip_u = quad([
            [0.0, 0.0],
            [0.0, len],
            [ut, len + top * ut],
            [ub, bottom * ub],
        ]);
        let strip_v = len * (b[0] + b[1]) / 2.0;
        let end = |j: usize, g: f64, reach: f64| {
            if reach == 0.0 {
                return 0.0;
            }
            let across = |u: f64| (b[j] + bp * g * u) * (1.0 - u / (a[j] + ap * g * u));
            simpson(across, 0.0, reach, n) * (1.0 + g * g).sqrt()
        };
        let bevel = simpson(
            |l| {
                let c3 = (1.0 - l) * ap * b[0] + l * bp * a[0];
                let qa = ap * ap + bp * bp + (ap * bp).powi(2);
                let qb = 2.0 * (a[0] * ap + b[0] * bp + ap * bp * c3);
                let qc = a[0] * a[0] + b[0] * b[0] + c3 * c3;
                let prim = |z: f64| {
                    let q = (qa * z * z + qb * z + qc).sqrt();
                    (2.0 * qa * z + qb) * q / (4.0 * qa)
                        + (4.0 * qa * qc - qb * qb) / (8.0 * qa.powf(1.5))
                            * (2.0 * qa * z + qb + 2.0 * qa.sqrt() * q).ln()
                };
                let w = 1.0 - l;
                let (lo, hi) = (
                    bottom * w * a[0] / (1.0 - bottom * w * ap),
                    (len + top * w * a[0]) / (1.0 - top * w * ap),
                );
                prim(hi) - prim(lo)
            },
            0.0,
            1.0,
            n,
        );
        [
            volume,
            strip_u,
            strip_v,
            end(1, top, ut),
            end(0, bottom, ub),
            bevel,
        ]
    }

    #[test]
    fn a_variable_chamfer_ends_on_oblique_faces_at_both_ends() {
        // The cube's upright edge at (10, 10), its top z = 10 + 0.3u and its bottom z = −0.2u in
        // u = 10 − x. On the face y = 10, out along u, the distance runs from 1 to 3; on the face
        // x = 10 from 2 to 1.5: a hyperbolic paraboloid.
        let (top, bottom) = (0.3, -0.2);
        let (wt, wb) = (
            [10.0 + 10.0 * top, -top, 0.0],
            [10.0 * bottom, -bottom, 0.0],
        );
        let b = cut_prism(&SQUARE, wt, wb);
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let from = pt([10.0, 10.0, 0.0]);
        let first = face(&b, "e1");
        let out = chamfer_variable(&b, e, from, first, [2.0, 1.5], [1.0, 3.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let (vol, area) = cut_prism_forms(&SQUARE, wt, wb);
        let [tool, su, sv, et, eb, bevel] =
            oblique_chamfer(10.0, [1.0, 3.0], [2.0, 1.5], top, bottom);
        close("oblique chamfer volume", measure::volume(&out), vol - tool);
        close(
            "oblique chamfer area",
            measure::area(&out),
            area - su - sv - et - eb + bevel,
        );
        let named = FaceName::new("c", "bevel");
        assert!(out.face_ids().any(|f| out.face(f).names.contains(&named)));
        // From 0 out along u at the bottom vertex, on its oblique face, to 3: the bevel meets the
        // bottom in the curve from the vertex to the contact on x = 10.
        let out = chamfer_variable(&b, e, from, first, [2.0, 1.5], [0.0, 3.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [tool, su, sv, et, eb, bevel] =
            oblique_chamfer(10.0, [0.0, 3.0], [2.0, 1.5], top, bottom);
        close(
            "line-ended oblique volume",
            measure::volume(&out),
            vol - tool,
        );
        close(
            "line-ended oblique area",
            measure::area(&out),
            area - su - sv - et - eb + bevel,
        );

        // The L-block's inside edge, its top z = 10 + 0.2u and bottom z = −0.15u in u = x − 10,
        // filled from 0 to 2 out along u and from 2 to 1 along v = y − 10 (its face x = 10, side
        // `e3`).
        let (top, bottom) = (0.2, -0.15);
        let (wt, wb) = ([10.0 - 10.0 * top, top, 0.0], [-10.0 * bottom, bottom, 0.0]);
        let b = cut_prism(&L, wt, wb);
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let first = face(&b, "e3");
        let out = chamfer_variable(&b, e, from, first, [2.0, 1.0], [0.0, 2.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let (vol, area) = cut_prism_forms(&L, wt, wb);
        let [tool, su, sv, et, eb, bevel] =
            oblique_chamfer(10.0, [0.0, 2.0], [2.0, 1.0], top, bottom);
        close("oblique concave volume", measure::volume(&out), vol + tool);
        close(
            "oblique concave area",
            measure::area(&out),
            area - su - sv + et + eb + bevel,
        );
    }

    #[test]
    fn a_concave_chamfer_with_a_distance_0_at_an_end_ends_in_a_line() {
        // The L-block's inside edge, out along u = x − 10 from 0 at the bottom to 2 at the top and
        // along v = y − 10 (its face x = 10, side `e3`) from 2 to 1: the tool's section at the
        // bottom is the line from the corner 2 along v.
        let b = l_block();
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let from = pt([10.0, 10.0, 0.0]);
        let first = face(&b, "e3");
        let out = chamfer_variable(&b, e, from, first, [2.0, 1.0], [0.0, 2.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [tool, su, sv, et, eb, bevel] = oblique_chamfer(10.0, [0.0, 2.0], [2.0, 1.0], 0.0, 0.0);
        assert_eq!(eb, 0.0);
        close(
            "line-ended chamfer volume",
            measure::volume(&out),
            3000.0 + tool,
        );
        close(
            "line-ended chamfer area",
            measure::area(&out),
            1400.0 - su - sv + et + bevel,
        );
        // The same with the line at the top.
        let out = chamfer_variable(&b, e, from, first, [1.0, 2.0], [2.0, 0.0], "c").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [tool, su, sv, et, eb, bevel] = oblique_chamfer(10.0, [2.0, 0.0], [1.0, 2.0], 0.0, 0.0);
        assert_eq!(et, 0.0);
        close(
            "top line-ended chamfer volume",
            measure::volume(&out),
            3000.0 + tool,
        );
        close(
            "top line-ended chamfer area",
            measure::area(&out),
            1400.0 - su - sv + eb + bevel,
        );
    }

    /// A block 20 × 10, 10 tall, its side y = 10 replaced by `curve` from (20, 10) to (0, 10),
    /// its other sides `e0` (y = 0), `e1` (x = 20) and `e3` (x = 0).
    fn curved_block(curve: Segment) -> Brep {
        let line = |a: [f64; 2], b: [f64; 2]| Segment::Line {
            a: Vec2::new(a[0], a[1]),
            b: Vec2::new(b[0], b[1]),
        };
        let lp = ProfileLoop {
            segments: vec![
                named(line([0.0, 0.0], [20.0, 0.0]), "e0"),
                named(line([20.0, 0.0], [20.0, 10.0]), "e1"),
                named(curve, "e2"),
                named(line([0.0, 10.0], [0.0, 0.0]), "e3"),
            ],
        };
        extrude(&Profile { loops: vec![lp] }, &Frame::WORLD, 10.0, "p").unwrap()
    }

    #[test]
    fn a_variable_blend_takes_a_face_with_an_elliptic_or_spline_edge_its_strip_keeps_clear_of() {
        // The block's far side dips to y = 4 at x = 10: half the ellipse of semi-axes 10 and 6
        // about (10, 10), or the parabola through (20, 10), (10, 4) and (0, 10), the quadratic
        // Bézier whose middle control point is (10, −2).
        let ellipse = Segment::Ellipse {
            center: Vec2::new(10.0, 10.0),
            rotation: 0.0,
            major: 10.0,
            minor: 6.0,
            start: 0.0,
            sweep: -PI,
        };
        let spline = Segment::Bezier {
            ctrl: vec![
                Vec2::new(20.0, 10.0),
                Vec2::new(10.0, -2.0),
                Vec2::new(0.0, 10.0),
            ],
            weights: vec![1.0; 3],
        };
        // The outline's area less the half ellipse (π·10·6/2) or the parabola's segment (⅔ of
        // its chord 20 times its depth 6), and the curve's length: `∫√(100 sin²t + 36 cos²t)`
        // over a half turn, or `∫|B′(t)| = ∫2√(100 + (12(2t − 1))²)` over [0, 1].
        let half_ellipse = simpson(
            |t| (100.0 * t.sin().powi(2) + 36.0 * t.cos().powi(2)).sqrt(),
            0.0,
            PI,
            2000,
        );
        let parabola = simpson(
            |t| 2.0 * (100.0 + (12.0 * (2.0 * t - 1.0)).powi(2)).sqrt(),
            0.0,
            1.0,
            2000,
        );
        let cases = [
            (ellipse, 200.0 - 30.0 * PI, half_ellipse),
            (spline, 200.0 - 80.0, parabola),
        ];
        for (curve, outline, length) in cases {
            let b = curved_block(curve);
            let (vol, area) = (outline * 10.0, 2.0 * outline + 10.0 * (40.0 + length));
            close("curved block volume", measure::volume(&b), vol);
            // The top edge along y = 0 rounded from 1 at x = 0 to 3 at x = 20: its strip on the
            // top reaches y = 3, short of the curve. Before, any such edge was refused.
            let e = edge(&b, [0.0, 0.0, 10.0], [20.0, 0.0, 10.0]);
            let from = pt([0.0, 0.0, 10.0]);
            let out = fillet_variable_section(&b, e, from, 1.0, 3.0, "v").unwrap();
            assert!(check(&out).is_empty(), "{:?}", check(&out));
            let [tool, faces, ends, round] = round_forms(20.0, PI / 2.0, 1.0, 3.0);
            close("clear round volume", measure::volume(&out), vol - tool);
            close(
                "clear round area",
                measure::area(&out),
                area - faces - ends + round,
            );
            // The chamfer 1 to 3 out on the top and 2 down the side, likewise.
            let top = face(&b, "end");
            let out = chamfer_variable(&b, e, from, top, [1.0, 3.0], [2.0, 2.0], "c").unwrap();
            assert!(check(&out).is_empty(), "{:?}", check(&out));
            close(
                "clear chamfer volume",
                measure::volume(&out),
                vol - 20.0 * (2.0 + 6.0) / 2.0 / 2.0,
            );
            // From 4 to 5, 4.5 at x = 10, the strip crosses the curve.
            let wide = fillet_variable_section(&b, e, from, 4.0, 5.0, "v");
            invalid(wide);
            let wide = chamfer_variable(&b, e, from, top, [4.0, 5.0], [2.0, 2.0], "c");
            invalid(wide);
        }
    }

    #[test]
    fn a_variable_blend_ends_on_a_plane_split_by_an_edge_through_its_vertex() {
        // The cube sewn from its faces, its top split along the diagonal from (10, 10, 10) to
        // (0, 0, 10): four faces meet at the top of the edge at (10, 10), the two beyond it on
        // one plane. The round ends on that plane as on the cube's whole top.
        let c = |x: f64, y: f64, z: f64| pt([x, y, z]);
        let face = |at: Point3, n: Vec3, ring: &[Point3]| {
            let spans = (0..ring.len())
                .map(|i| Span::line(ring[i], ring[(i + 1) % ring.len()]).unwrap())
                .collect();
            Piece::bounded(
                Surface::Plane(Plane {
                    frame: Frame::from_axis(at, n).unwrap(),
                }),
                vec![spans],
                "f",
            )
        };
        let (o, t) = (0.0, 10.0);
        let pieces = [
            face(
                c(o, o, o),
                -Vec3::Z,
                &[c(o, o, o), c(o, t, o), c(t, t, o), c(t, o, o)],
            ),
            face(c(t, t, t), Vec3::Z, &[c(t, t, t), c(o, t, t), c(o, o, t)]),
            face(c(t, t, t), Vec3::Z, &[c(t, t, t), c(o, o, t), c(t, o, t)]),
            face(
                c(o, o, o),
                -Vec3::Y,
                &[c(o, o, o), c(t, o, o), c(t, o, t), c(o, o, t)],
            ),
            face(
                c(t, t, t),
                Vec3::Y,
                &[c(t, t, o), c(o, t, o), c(o, t, t), c(t, t, t)],
            ),
            face(
                c(o, o, o),
                -Vec3::X,
                &[c(o, o, o), c(o, o, t), c(o, t, t), c(o, t, o)],
            ),
            face(
                c(t, t, t),
                Vec3::X,
                &[c(t, o, o), c(t, t, o), c(t, t, t), c(t, o, t)],
            ),
        ];
        let b = sew(&pieces, tol::LINEAR, "p").unwrap();
        assert!(check(&b).is_empty(), "{:?}", check(&b));
        let e = edge(&b, [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]);
        let top = b
            .vertex_ids()
            .find(|&v| b.vertex(v).point.dist(c(t, t, t)) < 1e-9)
            .unwrap();
        let mut at: Vec<FaceId> = b
            .coedge_ids()
            .filter(|&k| {
                [b.edge(b.coedge(k).edge).start, b.edge(b.coedge(k).edge).end].contains(&top)
            })
            .map(|k| b.coedge_face(k))
            .collect();
        at.sort();
        at.dedup();
        assert_eq!(at.len(), 4);
        let out = fillet_variable_section(&b, e, c(t, t, o), 1.0, 2.0, "v").unwrap();
        assert!(check(&out).is_empty(), "{:?}", check(&out));
        let [vol, faces, ends, round] = round_forms(10.0, PI / 2.0, 1.0, 2.0);
        close("split top volume", measure::volume(&out), 1000.0 - vol);
        close(
            "split top area",
            measure::area(&out),
            600.0 - faces - ends + round,
        );
    }
}
