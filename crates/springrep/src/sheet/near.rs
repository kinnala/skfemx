//! The points on a sheet's front within a distance of it, as the union of a piece for each face,
//! crease and corner (Rossignac and Requicha 1986): the slab each face sweeps moving along its
//! normal, the sector of the tube about each crease the front turns convex at that lies between
//! its two faces' normals, and the part of the ball about each corner where such creases meet that
//! lies within the cone of its faces' normals. Where the front turns concave the slabs overlap, cut
//! at the plane bisecting the crease where it closes to an acute wedge, and where two faces meet
//! tangentially their slabs share a side. A convex crease whose round is within tolerance of
//! a mitre also takes a shared side, with its neighboring pieces cut to meet it.

use crate::hash::HashMap;
use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use super::slab::{coedge_normal, offset_curve, offset_wall, sewn_slab};
use crate::{
    boolean::{
        self,
        domain::{Domain, Where},
    },
    ctx::Ctx,
    edit::{
        near::{ball, group_slab_of, slab_groups, slab_of},
        tweak::planes_or_faces,
    },
    error::{Error, Result},
    geom::{Circle, Curve, Line, NurbsSurface, Surface},
    loft::rail::{Hom, hom, interpolation_pieces, point},
    math::{Frame, Point3, Vec2, Vec3},
    pick::{concave_edges, convex_edges},
    profile::{NamedSegment, Profile},
    sew::{Piece, Span, join_caps, sew, simplest},
    sweep::{extrude, revolve},
    tol,
    topo::{Brep, CoedgeId, EdgeId, FaceId, FaceName, VertexId},
};

#[derive(Clone, Copy)]
pub(super) enum Source {
    OnSheet,
    Moved(FaceId),
    Round,
    Side,
}

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(why.to_string()))
}

/// Face `f`'s outward normal at the point of its surface nearest `p`.
fn outward(s: &Brep, f: FaceId, p: Point3) -> Vec3 {
    let face = s.face(f);
    let uv = crate::measure::face_params(s, f, p);
    let n = face.surface.normal(uv.x, uv.y);
    if face.reversed { -n } else { n }
}

/// The points within `d` of `sheet` on its front, as the union of its faces' slabs, its convex
/// creases' sectors and its corners' ball pieces. Entry `i` of the map gives the source of face
/// `i` of the solid. Faces on and moved from the sheet keep their names.
pub(super) fn front(ctx: &Ctx, sheet: &Brep, d: f64, feature: &str) -> Result<(Brep, Vec<Source>)> {
    let concave = concave_edges(sheet)?;
    let convex = convex_edges(sheet)?;
    let cuts = Mitres::new(sheet, d);
    let build = |cuts: &Mitres| assembled(ctx, sheet, d, feature, &concave, &convex, cuts);
    let result = build(&cuts);
    if result.is_err() && !cuts.edges.is_empty() {
        // A neighboring trim may end before reaching the mitre. Keep the exact round available.
        ctx.poll()?;
        return build(&Mitres::default()).or(result);
    }
    result
}

/// Union the same slabs, sectors and corner balls with either mitred or exact crease cuts.
fn assembled(
    ctx: &Ctx,
    sheet: &Brep,
    d: f64,
    feature: &str,
    concave: &[EdgeId],
    convex: &[EdgeId],
    cuts: &Mitres,
) -> Result<(Brep, Vec<Source>)> {
    let mut parts = Vec::new();
    let mut sources = Vec::new();
    // Faces on one closed extrusion that run round its whole curve between them take one slab,
    // trimmed as a whole past the curve's radius of curvature, as a solid's do: a part of the
    // curve alone may have its parallel cut away at its end.
    for group in slab_groups(sheet, sheet.face_ids()) {
        // Each slab with the faces it is of.
        let slabs: Vec<(Vec<FaceId>, Brep)> = match group[..] {
            [f] => vec![(vec![f], face_slab(sheet, f, d, feature, &mut sources)?)],
            _ => match group_slab(sheet, &group, d, feature, &mut sources) {
                Ok(slab) => vec![(group.clone(), slab)],
                // Faces that do not make one band round the curve take a slab each.
                Err(e) => {
                    let mut each = Vec::new();
                    for &f in &group {
                        let slab =
                            face_slab(sheet, f, d, feature, &mut sources).map_err(|_| e.clone())?;
                        each.push((vec![f], slab));
                    }
                    each
                }
            },
        };
        for (of, mut slab) in slabs {
            for f in of {
                slab = cuts.slab(sheet, f, slab)?;
                slab = mitred(sheet, f, slab, concave, d, feature)?;
            }
            parts.push(slab);
        }
    }
    let slabs = parts.len();
    let convex: Vec<_> = convex
        .iter()
        .copied()
        .filter(|e| !cuts.edges.contains_key(e))
        .collect();
    let mut fitted_ends = BTreeSet::new();
    for &e in &convex {
        let (part, fitted) = sector(sheet, e, d, feature, cuts)?;
        parts.push(part);
        if fitted {
            let edge = sheet.edge(e);
            fitted_ends.extend([edge.start, edge.end]);
        }
    }
    for v in corners(sheet, &convex, cuts)? {
        parts.push(corner(
            sheet,
            v,
            d,
            feature,
            fitted_ends.contains(&v),
            cuts,
        )?);
    }
    for (plane, normal) in apexes(sheet, d)? {
        parts.push(apex(&plane, normal, d, feature)?);
    }
    let union =
        |cells: &[Brep]| boolean::twins::union_all_in(ctx, &cells.iter().collect::<Vec<_>>());
    let joined = || match join_caps(&parts) {
        Ok(Some(groups)) => union(&groups).ok(),
        _ => None,
    };
    let solid = if !cuts.edges.is_empty() {
        joined().map_or_else(|| union(&parts), Ok)?
    } else {
        match union(&parts) {
            Err(e) if cuts.near_round => joined().ok_or(e),
            result => result,
        }?
    };
    for part in &parts[slabs..] {
        for f in part.face_ids() {
            if matches!(
                part.face(f).surface,
                Surface::Cylinder(_) | Surface::Torus(_) | Surface::Sphere(_) | Surface::Nurbs(_)
            ) {
                sources.push((boolean::face_domain(part, f), Source::Round));
            }
        }
    }
    // The union may split a face or give it a coplanar neighbor's frame. Locate each
    // surviving piece on its source even when several faces share a surface and names.
    let source = |g| {
        let face = boolean::face_domain(&solid, g);
        let uv = face.interior_point()?;
        let p = face.surface.eval(uv.x, uv.y);
        sources
            .iter()
            .find(|(domain, _)| {
                boolean::same_domain(&face.surface, &domain.surface)
                    && !matches!(domain.locate(p), Where::Outside)
            })
            .map(|&(_, source)| match source {
                // One slab lies over all the faces of a group: the piece is from the one under it.
                Source::Moved(f) => Source::Moved(under(sheet, f, p).unwrap_or(f)),
                source => source,
            })
    };
    let map = solid
        .face_ids()
        .map(|g| source(g).unwrap_or(Source::Side))
        .collect();
    Ok((solid, map))
}

/// The plane of each mitre and the rays where its two offset faces meet. At a vertex, the
/// two rays of a remaining sector span its end plane, also a cutting plane of the corner ball.
#[derive(Default)]
struct Mitres {
    edges: HashMap<EdgeId, Vec3>,
    rays: HashMap<(VertexId, FaceId), Vec3>,
    near_round: bool,
}

impl Mitres {
    /// The extra reach of the mitre is d(sec α − 1), α half the turn. Use
    /// sin² α / (cos α (1 + cos α)) so the comparison doesn't lose the small difference.
    fn new(sheet: &Brep, d: f64) -> Self {
        let mut cuts = Self::default();
        for e in sheet.edge_ids() {
            let &[cf, cg] = sheet.edge_uses(e) else {
                continue;
            };
            let x = sheet.edge(e);
            let Some(source) = &x.curve else { continue };
            let Span {
                curve: Curve::Line(l),
                t0,
                t1,
            } = simplest(Span::new(source.clone(), x.range.0, x.range.1))
            else {
                continue;
            };
            let Some((a, b)) = line_normals(
                sheet,
                &l,
                (t0, t1),
                sheet.coedge_face(cf),
                sheet.coedge_face(cg),
            ) else {
                continue;
            };
            // Even below the angle used to pick sharp edges, a thick slab can leave a gap.
            let along = if sheet.coedge(cf).reversed {
                -l.dir
            } else {
                l.dir
            };
            let cos = (a + b).norm() * 0.5;
            if a.cross(b).dot(along) <= tol::ANGULAR {
                continue;
            }
            let excess = d * (a - b).norm2() * 0.25 / (cos * (1.0 + cos));
            if excess > tol::LINEAR {
                // Keep the exact round. Limit the cap-joining retry to the band where a point
                // can still be within LINEAR of both the round and the tip of the mitre.
                cuts.near_round |= excess <= 2.0 * tol::LINEAR;
                continue;
            }
            let Some(n) = along.cross(a + b).unit() else {
                continue;
            };
            cuts.edges.insert(e, n);
        }
        // The end of a mitre can slide along the crease when the next wall is oblique. Its
        // ray is the intersection of the two actual wall planes there, not in general a+b.
        for lp in sheet.loop_ids() {
            let ring = &sheet.lp(lp).coedges;
            for (i, &c) in ring.iter().enumerate() {
                let prev = ring[(i + ring.len() - 1) % ring.len()];
                let edges = [prev, c].map(|co| sheet.coedge(co).edge);
                if !edges.iter().any(|e| cuts.edges.contains_key(e)) {
                    continue;
                }
                let f = sheet.coedge_face(c);
                let v = sheet.coedge_start(c);
                let normal = outward(sheet, f, sheet.vertex(v).point);
                let [a, b] = edges.map(|e| {
                    cuts.edges.get(&e).copied().unwrap_or_else(|| {
                        let edge = sheet.edge(e);
                        let t = if edge.start == v {
                            edge.range.0
                        } else {
                            edge.range.1
                        };
                        edge.curve
                            .as_ref()
                            .map_or(Vec3::ZERO, |curve| normal.cross(curve.d1(t).1))
                    })
                });
                if let Some(ray) = a.cross(b).unit() {
                    cuts.rays
                        .insert((v, f), if ray.dot(normal) > 0.0 { ray } else { -ray });
                }
            }
        }
        cuts
    }

    /// Direction from a corner to the far side of `f`, shared by the sector and ball cuts.
    fn ray(&self, sheet: &Brep, v: VertexId, f: FaceId) -> Vec3 {
        self.rays
            .get(&(v, f))
            .copied()
            .unwrap_or_else(|| outward(sheet, f, sheet.vertex(v).point))
    }

    /// A cap rotates only if the mitre replaced one of its bounding rays.
    fn cap(&self, sheet: &Brep, v: VertexId, f: FaceId, g: FaceId) -> Option<Vec3> {
        if !self.rays.contains_key(&(v, f)) && !self.rays.contains_key(&(v, g)) {
            return None;
        }
        self.ray(sheet, v, f).cross(self.ray(sheet, v, g)).unit()
    }

    /// Turn each wall swept by a mitred crease about its edge onto the shared plane.
    /// Moving the existing wall intersects it with its neighbors and preserves the slab's names.
    fn slab(&self, sheet: &Brep, f: FaceId, slab: Brep) -> Result<Brep> {
        if self.edges.is_empty() {
            return Ok(slab);
        }
        let mut moved = HashMap::default();
        for &lp in &sheet.face(f).loops {
            for &c in &sheet.lp(lp).coedges {
                let e = sheet.coedge(c).edge;
                let Some(&n) = self.edges.get(&e) else {
                    continue;
                };
                let x = sheet.edge(e);
                let p = sheet.vertex(x.start).point;
                let q = sheet.vertex(x.end).point;
                let normal = outward(sheet, f, p);
                let wall = slab.face_ids().find_map(|g| {
                    let Surface::Plane(pl) = &slab.face(g).surface else {
                        return None;
                    };
                    let z = pl.frame.z;
                    (z.dot(normal).abs() <= tol::ANGULAR
                        && [p, q]
                            .iter()
                            .all(|&r| (r - pl.frame.origin).dot(z).abs() <= tol::LINEAR)
                        && !matches!(
                            boolean::face_domain(&slab, g).locate(p.lerp(q, 0.5)),
                            boolean::domain::Where::Outside
                        ))
                    .then_some((g, z))
                });
                let Some((g, z)) = wall else {
                    return unsupported("a crease without a planar slab wall");
                };
                moved.insert(
                    g,
                    Frame::new(p, if z.dot(n) > 0.0 { n } else { -n }, q - p)?,
                );
            }
        }
        if moved.is_empty() {
            Ok(slab)
        } else {
            planes_or_faces(&slab, &moved)
        }
    }
}

/// The slab sheet face `f` sweeps moving `d` along its normal, its faces named as [`front`] says:
/// swept from a profile where the face's surface is a plane, an analytic surface of revolution or
/// an extrusion ([`slab_of`]), sewn from the face, its fitted offset and the walls its edges sweep
/// on a surface of revolution, a ruled surface or a B-spline surface ([`sewn_slab`]).
fn face_slab(
    sheet: &Brep,
    f: FaceId,
    d: f64,
    feature: &str,
    sources: &mut Vec<(Domain, Source)>,
) -> Result<Brep> {
    let surface = &sheet.face(f).surface;
    let mut out = match surface {
        Surface::Revolution(_) | Surface::Ruled(_) | Surface::Nurbs(_) => {
            sewn_slab(sheet, f, d, feature)?
        }
        _ => slab_of(&Ctx::NONE, sheet, f, d, feature)?,
    };
    let side: BTreeSet<FaceName> = std::iter::once(FaceName::new(feature, "side")).collect();
    for g in out.face_ids().collect::<Vec<_>>() {
        let domain = boolean::face_domain(&out, g);
        let on = boolean::same_domain(&domain.surface, surface);
        let names = if on {
            sources.push((domain, Source::OnSheet));
            sheet.face(f).names.clone()
        } else if matches!(surface, Surface::Nurbs(_))
            && matches!(domain.surface, Surface::Nurbs(_))
            && domain.interior_point().is_some_and(|uv| {
                // The fitted offset keeps the sheet's parameters. Its
                // position is fitted to tolerance, its derivatives are
                // not. Test the displacement along the original normal
                // and check that no nearer part of the sheet intervenes.
                let p = domain.surface.eval(uv.x, uv.y);
                let q = surface.eval(uv.x, uv.y);
                let sign = if sheet.face(f).reversed { -1. } else { 1. };
                let want = q + surface.normal(uv.x, uv.y) * (sign * d);
                let st = surface.project(p);
                p.dist(want) <= tol::LINEAR
                    && (p.dist(surface.eval(st.x, st.y)) - d).abs() <= tol::LINEAR
            })
        {
            sources.push((domain, Source::Moved(f)));
            sheet.face(f).names.clone()
        } else if far_side(&out, g, sheet, f, d) {
            // Past an axis or a center the far side can lie nearer the sheet than `d`: named after
            // the face, it is no offset of it.
            if nearest_at(&out, g, sheet, f, d) {
                sources.push((domain, Source::Moved(f)));
            }
            sheet.face(f).names.clone()
        } else {
            side.clone()
        };
        out.set_face_names(g, names);
    }
    Ok(out)
}

/// The one slab of sheet faces `group`, on one closed extrusion and run round its whole curve
/// between them ([`group_slab_of`]), its faces named as [`front`] says: each face lying on their
/// surface or on its offset after the sheet face it lies on or over, or after all of them where
/// its middle lies over none.
fn group_slab(
    sheet: &Brep,
    group: &[FaceId],
    d: f64,
    feature: &str,
    sources: &mut Vec<(Domain, Source)>,
) -> Result<Brep> {
    let mut out = group_slab_of(&Ctx::NONE, sheet, group, d, feature)?;
    let surface = &sheet.face(group[0]).surface;
    let side: BTreeSet<FaceName> = std::iter::once(FaceName::new(feature, "side")).collect();
    for g in out.face_ids().collect::<Vec<_>>() {
        let domain = boolean::face_domain(&out, g);
        let Some(uv) = domain.interior_point() else {
            continue;
        };
        let p = out.face(g).surface.eval(uv.x, uv.y);
        let on = boolean::same_domain(&out.face(g).surface, surface);
        let names = if on || group.iter().any(|&f| far_side(&out, g, sheet, f, d)) {
            let from = under(sheet, group[0], p);
            let source = if on {
                Source::OnSheet
            } else {
                Source::Moved(from.unwrap_or(group[0]))
            };
            sources.push((domain, source));
            match from {
                Some(f) => sheet.face(f).names.clone(),
                None => group
                    .iter()
                    .flat_map(|&f| sheet.face(f).names.clone())
                    .collect(),
            }
        } else {
            side.clone()
        };
        out.set_face_names(g, names);
    }
    Ok(out)
}

/// The face of `sheet` on face `f`'s surface, facing its way, that the point of the surface
/// nearest `p` lies in: of the faces of a group, the one a piece of its slab lies over.
fn under(sheet: &Brep, f: FaceId, p: Point3) -> Option<FaceId> {
    let face = sheet.face(f);
    let uv = face.surface.project(p);
    let foot = face.surface.eval(uv.x, uv.y);
    sheet.face_ids().find(|&h| {
        let other = sheet.face(h);
        other.surface == face.surface
            && other.reversed == face.reversed
            && !matches!(boolean::face_domain(sheet, h).locate(foot), Where::Outside)
    })
}

/// Whether face `g` of a slab lies `d` from sheet face `f`'s surface and parallel to it: the face
/// the slab's far side moved to.
fn far_side(slab: &Brep, g: FaceId, sheet: &Brep, f: FaceId, d: f64) -> bool {
    let Some(uv) = boolean::face_domain(slab, g).interior_point() else {
        return false;
    };
    let surface = &slab.face(g).surface;
    let p = surface.eval(uv.x, uv.y);
    let on = &sheet.face(f).surface;
    let n = surface.normal(uv.x, uv.y);
    // The point `d` back along the normal lies on the sheet's surface, square to it there: not
    // always the nearest point of the surface, as where the sweep has passed an axis or a center.
    [d, -d].into_iter().any(|s| {
        let q = p - n * s;
        let st = on.project(q);
        on.eval(st.x, st.y).dist(q) <= tol::LINEAR.max(1e-9 * d)
            && n.cross(on.normal(st.x, st.y)).norm() <= tol::TANGENT
    })
}

/// Whether face `g` of a slab lies `d` from the nearest point of sheet face `f`'s surface and
/// parallel to it there: the offset of the face.
fn nearest_at(slab: &Brep, g: FaceId, sheet: &Brep, f: FaceId, d: f64) -> bool {
    let Some(uv) = boolean::face_domain(slab, g).interior_point() else {
        return false;
    };
    let surface = &slab.face(g).surface;
    let p = surface.eval(uv.x, uv.y);
    let on = &sheet.face(f).surface;
    let st = on.project(p);
    let q = on.eval(st.x, st.y);
    (p.dist(q) - d).abs() <= tol::LINEAR.max(1e-9 * d)
        && surface
            .normal(uv.x, uv.y)
            .cross(on.normal(st.x, st.y))
            .norm()
            <= tol::TANGENT
}

/// Slab `slab` of sheet face `f` less what it sweeps past the plane bisecting each crease of
/// `concave` beside `f` whose faces' normals are more than a right angle apart. There the front
/// closes to an acute wedge, and the slab's side at the crease, along `f`'s normal, would leave the
/// wedge across the other face; past the bisecting plane every point is nearer that face, whose
/// slab holds it. The slabs so cut meet in the plane, and their union is the wedge's points within
/// `d` of its faces, its faces on the sheet running all the way to the crease.
fn mitred(
    sheet: &Brep,
    f: FaceId,
    mut slab: Brep,
    concave: &[EdgeId],
    d: f64,
    feature: &str,
) -> Result<Brep> {
    for &e in concave {
        let Some((a, b)) = faces_of(sheet, e) else {
            continue;
        };
        let g = match (a == f, b == f) {
            (true, false) => b,
            (false, true) => a,
            _ => continue,
        };
        let x = sheet.edge(e);
        let acute = |p: Point3| outward(sheet, f, p).dot(outward(sheet, g, p)) < -tol::ANGULAR;
        let Some(Curve::Line(l)) = &x.curve else {
            if x.curve.as_ref().is_some_and(|c| acute(c.eval(x.range.0))) {
                return unsupported("a sheet creased to an acute wedge along a curve");
            }
            continue;
        };
        let (t0, t1) = x.range;
        let p0 = l.origin + l.dir * t0;
        if !acute(p0) {
            continue;
        }
        let Some((nf, ng)) = line_normals(sheet, l, (t0, t1), f, g) else {
            return unsupported("a sheet creased to an acute wedge whose faces' normals turn");
        };
        let Some(bis) = (nf + ng).unit() else {
            return unsupported("a sheet folded flat on itself");
        };
        // The slab past the bisecting plane lies within d / cos α of the crease, α the angle
        // from either normal to the bisector: the moved face crosses the plane that far out.
        let reach = 2.0 * d / nf.dot(bis);
        let fr = Frame::new(p0, l.dir, bis)?;
        let away = if nf.dot(l.dir.cross(bis)) > 0.0 {
            reach
        } else {
            -reach
        };
        let p = Vec2::new;
        let mut pts = [
            p(-reach, 0.0),
            p(reach, 0.0),
            p(reach, away),
            p(-reach, away),
        ];
        if away < 0.0 {
            pts.reverse();
        }
        let side = format!("{feature}.side");
        let past = extrude(
            &Profile::polygon(&pts, &[side.as_str(); 4]),
            &fr,
            t1 - t0,
            feature,
        )?;
        slab = boolean::difference(&slab, &past)?;
    }
    Ok(slab)
}

/// The outward normals of faces `f` and `g` along line `l` from `t0` to `t1`, if each keeps its
/// direction along it, as [`plane_fixed`] decides: then the plane bisecting an acute wedge
/// ([`mitred`]) and the sector about a convex crease ([`sector`]) are each one prism along it.
/// Otherwise none are given, and the crease is refused.
fn line_normals(
    sheet: &Brep,
    l: &Line,
    (t0, t1): (f64, f64),
    f: FaceId,
    g: FaceId,
) -> Option<(Vec3, Vec3)> {
    let p0 = l.origin + l.dir * t0;
    let p1 = l.origin + l.dir * t1;
    let (nf, ng) = (outward(sheet, f, p0), outward(sheet, g, p0));
    (plane_fixed(&sheet.face(f).surface, p0, p1, nf)
        && plane_fixed(&sheet.face(g).surface, p0, p1, ng))
    .then_some((nf, ng))
}

/// Whether `surface` keeps one tangent plane, normal to `n`, along the straight segment from `p0`
/// to `p1` on it, decided from the surface's definition rather than from points along the line.
///
/// - A plane always does; so do a cylinder, a cone and an extrusion, each of whose straight lines
///   is a ruling (or lies in a flat strip) along which the tangent plane is fixed.
/// - A surface of revolution does where the segment lies in a half plane bounded by the axis: it
///   is then part of a meridian, the profile straight there, and the normal lies in the meridian's
///   plane square to it. A line off every such plane (a hyperboloid's) turns the normal; one
///   crossing the axis passes from one meridian to the other through a point where the normal is
///   not defined. Both are refused, as is a line on a plane turned about its normal that misses
///   the axis, whose normal is in fact fixed: the decision reads only the line against the axis.
/// - A ruled surface does where the segment is a ruling and the surface is developable along it:
///   the ruling `b − a` and the two curves' derivatives `a′`, `b′` there lie in one plane, which
///   then holds the derivative across, `(1 − v)·a′ + v·b′`, all along the ruling.
/// - A B-spline surface does where the segment is an isoparametric line whose control points, and
///   those of the derivative across it, lie in the plane (`NurbsSurface::tangent_plane_fixed`).
///   A straight crease along no isoparametric line is refused.
/// - A sphere and a torus hold no straight line.
pub(super) fn plane_fixed(surface: &Surface, p0: Point3, p1: Point3, n: Vec3) -> bool {
    let Some(dir) = (p1 - p0).unit() else {
        return false;
    };
    match surface {
        Surface::Plane(_) | Surface::Cylinder(_) | Surface::Cone(_) | Surface::Extrusion(_) => true,
        Surface::Revolution(r) => {
            let Some(axis) = r.axis.unit() else {
                return false;
            };
            // Each end out from the axis; the segment lies in the half plane through the axis
            // and the end further out where the other end does, the plane's points being their
            // straight combinations.
            let radial = |p: Point3| {
                let q = p - r.origin;
                q - axis * q.dot(axis)
            };
            let (a, b) = (radial(p0), radial(p1));
            let (far, near) = if a.norm() >= b.norm() { (a, b) } else { (b, a) };
            let Some(out) = far.unit() else {
                return false;
            };
            near.dot(axis.cross(out)).abs() <= tol::LINEAR && near.dot(out) >= -tol::LINEAR
        }
        Surface::Ruled(r) => {
            let u = surface.project(p0.lerp(p1, 0.5)).x;
            let along = |c: &Curve, range: (f64, f64)| {
                let (q, d) = c.d1(range.0 + u * (range.1 - range.0));
                (q, d * (range.1 - range.0))
            };
            let ((a, da), (b, db)) = (along(&r.a, r.a_range), along(&r.b, r.b_range));
            let Some(rule) = (b - a).unit() else {
                return false;
            };
            let off = |p: Point3| (p - a) - rule * (p - a).dot(rule);
            off(p0).norm() <= tol::LINEAR
                && off(p1).norm() <= tol::LINEAR
                && rule.dot(da.cross(db)).abs() <= tol::ANGULAR * da.norm() * db.norm()
        }
        Surface::Nurbs(s) => {
            let (a, b) = (surface.project(p0), surface.project(p1));
            s.tangent_plane_fixed(true, (a.x + b.x) / 2.0, (a.y, b.y), p0, dir, n)
                || s.tangent_plane_fixed(false, (a.y + b.y) / 2.0, (a.x, b.x), p0, dir, n)
        }
        Surface::Sphere(_) | Surface::Torus(_) => false,
    }
}

/// The two faces using edge `e`.
fn faces_of(sheet: &Brep, e: EdgeId) -> Option<(FaceId, FaceId)> {
    match sheet.edge_uses(e) {
        [a, b] => Some((sheet.coedge_face(*a), sheet.coedge_face(*b))),
        _ => None,
    }
}

/// The profile of the sector of radius `d` about `center` from direction `a` to direction `b`, the
/// lesser way round, its sides named `<feature>.round`.
fn sector_profile(center: Vec2, a: Vec2, b: Vec2, d: f64, feature: &str) -> Profile {
    let (from, to) = (a.y.atan2(a.x), b.y.atan2(b.x));
    let sweep = (to - from + PI).rem_euclid(TAU) - PI;
    let (start, sweep) = if sweep >= 0.0 {
        (from, sweep)
    } else {
        (to, -sweep)
    };
    let polar = |t: f64| center + Vec2::new(t.cos(), t.sin()) * d;
    let name = format!("{feature}.round");
    Profile::outline(vec![
        NamedSegment::line(center, polar(start), &name),
        NamedSegment::arc(center, d, start, sweep, &name),
        NamedSegment::line(polar(start + sweep), center, &name),
    ])
}

/// Every face of `b` named `<feature>.round`.
fn rounded(mut b: Brep, feature: &str) -> Brep {
    let name: BTreeSet<FaceName> = std::iter::once(FaceName::new(feature, "round")).collect();
    for g in b.face_ids().collect::<Vec<_>>() {
        b.set_face_names(g, name.clone());
    }
    b
}

/// The sector of the tube of radius `d` about crease `e` between its two faces' normals: a straight
/// crease's whose normals keep their directions along it, extruded, and a circle's whose normals
/// turn with it about its axis, turned. Any other curve takes a fitted sector, which the returned
/// flag marks.
fn sector(sheet: &Brep, e: EdgeId, d: f64, feature: &str, cuts: &Mitres) -> Result<(Brep, bool)> {
    let &[cf, cg] = sheet.edge_uses(e) else {
        return unsupported("a crease of a sheet used by other than two faces");
    };
    let (f, g) = (sheet.coedge_face(cf), sheet.coedge_face(cg));
    let x = sheet.edge(e);
    let Some(source) = &x.curve else {
        return unsupported("a rounded crease along a degenerate edge");
    };
    let Span { curve, t0, t1 } = simplest(Span::new(source.clone(), x.range.0, x.range.1));
    let at = |k: usize| t0 + (t1 - t0) * k as f64 / 4.0;
    let fixed = || unsupported("a rounded crease whose faces' normals turn along it");
    let solid = match &curve {
        Curve::Line(l) => {
            let p0 = l.origin + l.dir * t0;
            let Some((nf, ng)) = line_normals(sheet, l, (t0, t1), f, g) else {
                return fixed();
            };
            let fr = Frame::new(p0, l.dir, nf)?;
            let flat = |v: Vec3| {
                let l = fr.dir_to_local(v);
                Vec2::new(l.x, l.y)
            };
            let profile = sector_profile(Vec2::ZERO, flat(nf), flat(ng), d, feature);
            let ends = [(x.start, t0, l.dir), (x.end, t1, -l.dir)];
            let mut extension = [0.0; 2];
            for (i, (v, _, into)) in ends.iter().enumerate() {
                if let Some(n) = cuts.cap(sheet, *v, f, g) {
                    if n.dot(*into).abs() <= tol::ANGULAR {
                        return unsupported("a sector along a mitre plane");
                    }
                    extension[i] = d * (1.0 + n.cross(*into).norm() / n.dot(*into).abs());
                }
            }
            let start = fr.translated(-l.dir * extension[0]);
            let mut solid = extrude(
                &profile,
                &start,
                t1 - t0 + extension[0] + extension[1],
                feature,
            )?;
            for (v, t, into) in ends {
                if let Some(n) = cuts.cap(sheet, v, f, g) {
                    let keep = if n.dot(into) > 0.0 { n } else { -n };
                    let half = boolean::half_space(&solid, l.origin + l.dir * t, keep)?;
                    solid = boolean::intersection(&solid, &half)?;
                }
            }
            solid
        }
        Curve::Circle(c) => {
            let axis = c.frame.z;
            // A normal as (out from the axis, along it) at parameter t, if it has no part along
            // the circle.
            let meridian = |n: Vec3, t: f64| {
                let r = c.frame.radial(t);
                (n.dot(axis.cross(r)).abs() <= tol::ANGULAR)
                    .then(|| Vec2::new(n.dot(r), n.dot(axis)))
            };
            let normals = |t: f64| {
                let p = curve.eval(t);
                meridian(outward(sheet, f, p), t).zip(meridian(outward(sheet, g, p), t))
            };
            let Some((nf, ng)) = normals(t0) else {
                return fixed();
            };
            for k in 1..=4 {
                match normals(at(k)) {
                    Some((a, b)) if a.dist(nf) <= tol::ANGULAR && b.dist(ng) <= tol::ANGULAR => {}
                    _ => return fixed(),
                }
            }
            let center = Vec2::new(c.radius, 0.0);
            let profile = sector_profile(center, nf, ng, d, feature);
            let reach = (0..=64).any(|k| {
                let a = nf.y.atan2(nf.x);
                let b = ng.y.atan2(ng.x);
                let sweep = (b - a + PI).rem_euclid(TAU) - PI;
                let t = a + sweep * k as f64 / 64.0;
                center.x + d * t.cos() < tol::LINEAR
            });
            if reach {
                return unsupported("a rounded crease about a circle whose round reaches its axis");
            }
            let x0 = c.frame.radial(t0);
            let plane = Frame::new(c.frame.origin, -axis.cross(x0), x0)?;
            let turn = (t1 - t0).min(TAU);
            revolve(&profile, &plane, c.frame.origin, axis, turn, feature)?
        }
        _ => {
            if x.start == x.end {
                return unsupported("a rounded crease that closes on itself");
            }
            let solid = fitted_sector(sheet, [cf, cg], source, x.range, d, feature)?;
            return Ok((rounded(solid, feature), true));
        }
    };
    Ok((rounded(solid, feature), false))
}

const ROUND_FIT: f64 = tol::LINEAR / 10.0;
const MAX_ROUND_STATIONS: usize = 512;

fn arc_controls(c: Point3, a: Vec3, b: Vec3, d: f64) -> Result<[Hom; 3]> {
    let w = (0.5 * (1.0 + a.dot(b).clamp(-1.0, 1.0))).sqrt();
    if w <= tol::ANGULAR {
        return unsupported("a rounded crease whose faces fold back on each other");
    }
    // The end tangents meet at the middle control, weighted by the cosine of half the turn.
    let middle = c + (a + b) * (d / (2.0 * w * w));
    Ok([hom(c + a * d, 1.0), hom(middle, w), hom(c + b * d, 1.0)])
}

fn arc_middle(controls: [Hom; 3]) -> Point3 {
    point(std::array::from_fn(|i| {
        0.25 * controls[0][i] + 0.5 * controls[1][i] + 0.25 * controls[2][i]
    }))
}

fn fit_round(
    curve: &Curve,
    (t0, t1): (f64, f64),
    arc_at: impl Fn(f64) -> Result<[Hom; 3]>,
) -> Result<NurbsSurface> {
    let mut breaks = vec![t0];
    breaks.extend(curve.breakpoints(t0, t1));
    breaks.push(t1);
    let limit = (MAX_ROUND_STATIONS - 1) / (breaks.len() - 1);
    if limit < 3 {
        return Err(Error::Numerical(
            "a rounded crease with too many spans to fit its arcs".into(),
        ));
    }
    let mut per = 8.min(limit);
    loop {
        let fine: Vec<_> = breaks
            .windows(2)
            .flat_map(|b| {
                (0..2 * per).map(move |k| b[0] + (b[1] - b[0]) * k as f64 / (2 * per) as f64)
            })
            .chain([t1])
            .collect();
        let arcs: Vec<_> = fine.iter().map(|&t| arc_at(t)).collect::<Result<_>>()?;
        let stations: Vec<_> = fine.iter().step_by(2).copied().collect();
        let along = interpolation_pieces(&stations, per)?;
        let rows: [Vec<Hom>; 3] = std::array::from_fn(|k| {
            let data: Vec<_> = arcs.iter().step_by(2).map(|arc| arc[k]).collect();
            along.apply(&data)
        });
        let mut worst: f64 = 0.0;
        for i in (1..fine.len()).step_by(2) {
            let got = std::array::from_fn(|k| along.eval(&rows[k], fine[i]));
            for (control, target) in got.into_iter().zip(arcs[i]) {
                worst = worst.max(point(control).dist(point(target)));
            }
            worst = worst.max(arc_middle(got).dist(arc_middle(arcs[i])));
        }
        if worst <= ROUND_FIT || (per == limit && worst <= tol::LINEAR) {
            let count = rows[0].len();
            let (points, weights) = (0..count)
                .flat_map(|i| rows.iter().map(move |row| (point(row[i]), row[i][3])))
                .unzip();
            return NurbsSurface::new(
                (along.degree, 2),
                (along.knots, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                (count, 3),
                points,
                Some(weights),
            );
        }
        if per == limit {
            return Err(Error::Numerical(format!(
                "a rounded crease whose round misses its arcs by {worst:e} mm at the fit limit"
            )));
        }
        per = (2 * per).min(limit);
    }
}

fn fitted_sector(
    sheet: &Brep,
    [cf, cg]: [CoedgeId; 2],
    curve: &Curve,
    range: (f64, f64),
    d: f64,
    feature: &str,
) -> Result<Brep> {
    let (t0, t1) = range;
    let nf = |t| coedge_normal(sheet, cf, t);
    let ng = |t| coedge_normal(sheet, cg, t);
    let round = fit_round(curve, range, |t| {
        arc_controls(curve.eval(t), nf(t), ng(t), d)
    })?;
    let far_f = offset_curve(sheet, cf, curve, range, d)?;
    let far_g = offset_curve(sheet, cg, curve, range, d)?;
    let end = |t| {
        let (c, a, b) = (curve.eval(t), nf(t), ng(t));
        let Some(axis) = a.cross(b).unit() else {
            return unsupported("a rounded crease whose faces' normals are parallel at an end");
        };
        let arc = Span::new(
            Curve::Circle(Circle {
                frame: Frame::new(c, axis, a)?,
                radius: d,
            }),
            0.0,
            a.dot(b).clamp(-1.0, 1.0).acos(),
        );
        let cap = Piece::planar(
            vec![vec![
                Span::line(c, c + a * d)?,
                arc.clone(),
                Span::line(c + b * d, c)?,
            ]],
            "end",
        )?;
        Ok((arc, cap))
    };
    let (arc0, cap0) = end(t0)?;
    let (arc1, cap1) = end(t1)?;
    sew(
        &[
            offset_wall(curve, &far_f, range, false)?,
            offset_wall(curve, &far_g, range, false)?,
            Piece::bounded(
                Surface::Nurbs(Box::new(round)),
                vec![vec![
                    Span::new(far_f, t0, t1),
                    arc1,
                    Span::new(far_g, t1, t0),
                    Span::new(arc0.curve, arc0.t1, arc0.t0),
                ]],
                "round",
            ),
            cap0,
            cap1,
        ],
        tol::LINEAR,
        feature,
    )
}

/// The vertices of `sheet` where two or more creases in `convex` meet other than running on into
/// each other tangentially: the corners whose ball pieces the sectors leave uncovered. When a
/// mitre leaves only two sectors, their end rays span the same cap from opposite sides; there
/// is no solid angle left between them for a ball piece. A corner needing a ball is refused
/// on the sheet's boundary or beside a crease turned the other way.
fn corners(sheet: &Brep, convex: &[EdgeId], cuts: &Mitres) -> Result<Vec<VertexId>> {
    let mut leaving: HashMap<VertexId, Vec<Vec3>> = HashMap::default();
    for &e in convex {
        let x = sheet.edge(e);
        let Some(c) = &x.curve else { continue };
        let (_, d0) = c.d1(x.range.0);
        let (_, d1) = c.d1(x.range.1);
        leaving.entry(x.start).or_default().push(d0);
        leaving.entry(x.end).or_default().push(-d1);
    }
    let concave = concave_edges(sheet)?;
    let mut out = Vec::new();
    for (v, dirs) in leaving {
        let smooth = dirs.len() == 2
            && dirs[0]
                .unit()
                .zip(dirs[1].unit())
                .is_some_and(|(a, b)| a.dot(b) <= -1.0 + tol::ANGULAR);
        if dirs.len() < 2 || smooth || (dirs.len() == 2 && cuts.rays.keys().any(|&(at, _)| at == v))
        {
            continue;
        }
        let touches = |e: EdgeId| {
            let x = sheet.edge(e);
            x.start == v || x.end == v
        };
        if sheet
            .edge_ids()
            .any(|e| touches(e) && (sheet.edge_uses(e).len() == 1 || concave.contains(&e)))
        {
            return unsupported(
                "a rounded corner of a sheet on its boundary or beside a crease turned the other way",
            );
        }
        out.push(v);
    }
    out.sort();
    Ok(out)
}

/// The part of the ball of radius `d` about corner `v` within the cone its faces' normals span:
/// the ball cut by each plane through `v` that two of the normals span and the rest lie on one side
/// of.
fn corner(
    sheet: &Brep,
    v: VertexId,
    d: f64,
    feature: &str,
    fitted: bool,
    cuts: &Mitres,
) -> Result<Brep> {
    let p = sheet.vertex(v).point;
    let mut normals: Vec<Vec3> = Vec::new();
    for c in sheet.coedge_ids() {
        let x = sheet.edge(sheet.coedge(c).edge);
        if x.start != v && x.end != v {
            continue;
        }
        let n = cuts.ray(sheet, v, sheet.coedge_face(c));
        if !normals
            .iter()
            .any(|m| m.cross(n).norm() <= tol::ANGULAR && m.dot(n) > 0.0)
        {
            if fitted && normals.iter().any(|m| m.dot(n).abs() > tol::ANGULAR) {
                return unsupported(
                    "a rounded corner of a curved crease whose normals are not square",
                );
            }
            normals.push(n);
        }
    }
    let mut piece = ball(p, d, feature)?;
    for i in 0..normals.len() {
        for j in i + 1..normals.len() {
            let Some(m) = normals[i].cross(normals[j]).unit() else {
                continue;
            };
            let sides: Vec<f64> = normals.iter().map(|n| n.dot(m)).collect();
            let m = if sides.iter().all(|&s| s >= -tol::ANGULAR) {
                m
            } else if sides.iter().all(|&s| s <= tol::ANGULAR) {
                -m
            } else {
                continue;
            };
            let outside = boolean::half_space(&piece, p, -m)?;
            piece = boolean::difference(&piece, &outside)?;
        }
    }
    Ok(piece)
}

/// The apexes of the cone faces of `sheet` that its front turns convex at, where the faces close
/// round the apex and the faces moved `d` end off the axis: every face there lies on the one nappe
/// of the one cone, no edge there is free, and the front leans out from the axis. Each comes with
/// the frame of a plane through the axis, its origin at the apex, its x axis out from the axis and
/// its y axis along the way the front leans, and the front normal in that plane.
pub(super) fn apexes(sheet: &Brep, d: f64) -> Result<Vec<(Frame, Vec2)>> {
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for c in sheet.coedge_ids() {
        let f = sheet.coedge_face(c);
        let x = sheet.edge(sheet.coedge(c).edge);
        let v = x.start;
        let face = sheet.face(f);
        let Surface::Cone(cone) = &face.surface else {
            continue;
        };
        if x.curve.is_some() || sheet.is_vertex_loop(sheet.coedge(c).lp) || seen.contains(&v) {
            continue;
        }
        seen.push(v);
        let p = sheet.vertex(v).point;
        let side = |g: FaceId| {
            let uv = boolean::face_domain(sheet, g).interior_point()?;
            Some((sheet.face(g).surface.eval(uv.x, uv.y) - p).dot(cone.frame.z))
        };
        let Some(uv) = boolean::face_domain(sheet, f).interior_point() else {
            return unsupported("a cone face with no interior point");
        };
        let own = (face.surface.eval(uv.x, uv.y) - p).dot(cone.frame.z);
        let closed = sheet.edge_ids().all(|e| {
            let y = sheet.edge(e);
            let uses = sheet.edge_uses(e);
            (y.start != v && y.end != v)
                || ((y.curve.is_none() || uses.len() == 2)
                    && uses.iter().all(|&u| {
                        let g = sheet.coedge_face(u);
                        boolean::same_domain(&sheet.face(g).surface, &face.surface)
                            && side(g).is_some_and(|s| s * own > 0.0)
                    }))
        });
        if !closed {
            continue;
        }
        let n = face.surface.normal(uv.x, uv.y);
        let n = if face.reversed { -n } else { n };
        let axis = cone.frame.z;
        let off = face.surface.eval(uv.x, uv.y) - cone.frame.origin;
        let Some(away) = (off - axis * off.dot(axis)).unit() else {
            return unsupported("a cone face on its axis");
        };
        if d * n.dot(away) <= tol::LINEAR {
            continue;
        }
        let axis = if n.dot(axis) > 0.0 { axis } else { -axis };
        let plane = Frame::new(p, -axis.cross(cone.frame.x), cone.frame.x)?;
        out.push((plane, Vec2::new(n.dot(away), n.dot(axis))));
    }
    Ok(out)
}

/// The part of the ball of radius `d` about an apex that the front normals there sweep: the sector
/// from `normal` to the y axis of `plane`, turned about that axis.
fn apex(plane: &Frame, normal: Vec2, d: f64, feature: &str) -> Result<Brep> {
    let profile = sector_profile(Vec2::ZERO, normal, Vec2::new(0.0, 1.0), d, feature);
    let turned = revolve(&profile, plane, plane.origin, plane.y, TAU, feature)?;
    Ok(rounded(turned, feature))
}
