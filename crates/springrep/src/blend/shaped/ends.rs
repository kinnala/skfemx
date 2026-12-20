//! Where a section blend ends. Its tool, a prism along a straight edge or a ring about a circular
//! one, would run on past the edge and take whatever else of the solid lies along the same line or
//! round the same ring. It ends instead on the face at each end of the edge's run, the edges that
//! continue it between the same two faces on the same line or circle, as a cylinder's rim does
//! across the seam of its side.

use crate::{
    boolean::same_domain,
    error::{Error, Result},
    geom::{Curve, Surface},
    math::{Point3, Vec3},
    tol,
    topo::{Brep, EdgeId, FaceId, VertexId},
};

/// The edges that continue a blended edge between its two faces, it among them, and the vertices
/// the run ends at, the one it reaches backward from the edge's start first: none for a whole
/// ring.
#[derive(Clone, Debug)]
pub(super) struct Run {
    pub(super) edges: Vec<EdgeId>,
    pub(super) stops: Vec<VertexId>,
}

/// The faces of the edges at `v`.
fn faces_at(s: &Brep, v: VertexId) -> Vec<FaceId> {
    let mut out: Vec<FaceId> = s
        .coedge_ids()
        .filter(|&c| {
            let y = s.edge(s.coedge(c).edge);
            y.start == v || y.end == v
        })
        .map(|c| s.coedge_face(c))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The faces either side of `y`, sorted.
fn faces_of(s: &Brep, y: EdgeId) -> Vec<FaceId> {
    let mut out: Vec<FaceId> = s
        .coedge_ids()
        .filter(|&c| s.coedge(c).edge == y)
        .map(|c| s.coedge_face(c))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Whether `a` and `b` lie on one line, or on one circle.
fn one_curve(a: &Curve, b: &Curve) -> bool {
    match (a, b) {
        (Curve::Line(p), Curve::Line(q)) => {
            p.dir.cross(q.dir).norm() <= tol::ANGULAR
                && (q.origin - p.origin).cross(p.dir).norm() <= tol::LINEAR
        }
        (Curve::Circle(p), Curve::Circle(q)) => {
            p.frame.z.cross(q.frame.z).norm() <= tol::ANGULAR
                && p.frame.origin.dist(q.frame.origin) <= tol::LINEAR
                && (p.radius - q.radius).abs() <= tol::LINEAR
        }
        _ => false,
    }
}

/// The run of edges through `e` between `faces`: on across each vertex where no other face meets
/// them and one edge between the same faces goes on along the same line or circle.
pub(super) fn run_of(s: &Brep, e: EdgeId, faces: [FaceId; 2]) -> Run {
    let mut pair = faces.to_vec();
    pair.sort();
    let mut edges = vec![e];
    let mut stops = Vec::new();
    let curve = s.edge(e).curve.clone();
    for from in [s.edge(e).start, s.edge(e).end] {
        let (mut v, mut cur) = (from, e);
        loop {
            if faces_at(s, v) != pair {
                stops.push(v);
                break;
            }
            let next: Vec<EdgeId> = s
                .edge_ids()
                .filter(|&y| {
                    let x = s.edge(y);
                    y != cur
                        && (x.start == v || x.end == v)
                        && faces_of(s, y) == pair
                        && match (&x.curve, &curve) {
                            (Some(a), Some(b)) => one_curve(a, b),
                            _ => false,
                        }
                })
                .collect();
            let [y] = next[..] else {
                stops.push(v);
                break;
            };
            if y == e {
                // Round a whole ring and back.
                return Run {
                    edges,
                    stops: Vec::new(),
                };
            }
            if !edges.contains(&y) {
                edges.push(y);
            }
            let x = s.edge(y);
            v = if x.start == v { x.end } else { x.start };
            cur = y;
        }
    }
    if s.edge(e).start == s.edge(e).end {
        stops.clear();
    }
    Run { edges, stops }
}

/// The planes a section blend's tool along the edges `run`, between `faces`, ends on: at each end of its run
/// whose point `keep` holds, the one other face there, which must be flat, as a point on it and its
/// normal toward the edge. Ended there, the section stops on that face exactly, whether it runs out
/// into air or into a wall.
pub(super) fn ends_of(
    s: &Brep,
    run: &Run,
    faces: [FaceId; 2],
    keep: &dyn Fn(Point3) -> bool,
) -> Result<Vec<(Point3, Vec3)>> {
    let mut out = Vec::new();
    for &v in &run.stops {
        let at = s.vertex(v).point;
        if !keep(at) {
            continue;
        }
        // The middle of the run's edge that ends here, on the inner side of the end's plane.
        let Some(inner) = run
            .edges
            .iter()
            .map(|&y| s.edge(y))
            .find(|x| x.start == v || x.end == v)
            .and_then(|x| Some(x.curve.as_ref()?.eval(0.5 * (x.range.0 + x.range.1))))
        else {
            return Err(Error::InvalidInput("a blended edge with no curve".into()));
        };
        if faces_at(s, v).iter().filter(|f| !faces.contains(f)).count() != 1 {
            return Err(Error::Unsupported(
                "a section blend whose edge ends where other than three faces meet".into(),
            ));
        }
        let (at, n, _) = end_plane(s, v, faces, inner)?;
        out.push((at, n));
    }
    Ok(out)
}

/// The plane a blend's tool ends on at `v`, where an edge between `faces` ends whose inner side
/// holds `inner`: a point on it, its unit normal toward that side, and the faces at `v` other than
/// `faces`, which must all be flat and lie on it. More than one face lies there only where a plane
/// is split by edges through `v`; faces beyond the end that are not one plane give the tool no one
/// plane to end on.
pub(super) fn end_plane(
    s: &Brep,
    v: VertexId,
    faces: [FaceId; 2],
    inner: Point3,
) -> Result<(Point3, Vec3, Vec<FaceId>)> {
    let at = s.vertex(v).point;
    let others: Vec<FaceId> = faces_at(s, v)
        .into_iter()
        .filter(|&f| {
            let flush = |g| same_domain(&s.face(f).surface, &s.face(g).surface);
            !faces.iter().any(|&g| f == g || flush(g))
        })
        .collect();
    if others.is_empty() {
        return Err(Error::Unsupported(
            "a section blend whose edge ends where other than three faces meet".into(),
        ));
    }
    let mut normal: Option<Vec3> = None;
    for &f in &others {
        let Surface::Plane(pl) = &s.face(f).surface else {
            return Err(Error::Unsupported(
                "a section blend whose edge ends on a face that is not flat".into(),
            ));
        };
        match normal {
            None => normal = Some(pl.frame.z),
            Some(n) => {
                if n.cross(pl.frame.z).norm() > tol::ANGULAR
                    || (pl.frame.origin - at).dot(n).abs() > tol::LINEAR
                {
                    return Err(Error::Unsupported(
                        "a section blend whose edge ends where the faces beyond it are not one \
                         plane"
                            .into(),
                    ));
                }
            }
        }
    }
    let n = normal.expect("a face beyond the end");
    let n = if (inner - at).dot(n) < 0.0 { -n } else { n };
    if (inner - at).dot(n) <= tol::LINEAR {
        return Err(Error::Unsupported(
            "a section blend whose edge runs along the face it ends on".into(),
        ));
    }
    Ok((at, n, others))
}
