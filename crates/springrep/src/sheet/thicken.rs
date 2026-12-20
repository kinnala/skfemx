//! Offsetting a sheet and thickening it into a solid.

use super::{
    copy::{copied, flipped},
    near::{Source, apexes, front},
};
use crate::{
    boolean::{
        self,
        domain::{OnBoundary, Where},
    },
    check,
    ctx::Ctx,
    edit,
    error::{Error, Result, invalid},
    geom::Surface,
    math::Vec2,
    pick::convex_edges,
    tol,
    topo::{Brep, CoedgeSpec, FaceId, PCurve, VertexId},
};

/// How a thickened sheet closes the gap its moved faces leave where they part, at a crease its
/// thickened side turns convex at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corners {
    /// The moved faces extended until they meet.
    Sharp,
    /// The tube about the crease, and the ball about a corner where such creases meet: the points
    /// within the thickness of the sheet.
    Rounded,
}

/// The solid `sheet` sweeps moving from `back` behind it to `front` in front of it along its
/// faces' normals, each at least zero: the sheet's faces moved `front` along their normals and
/// `back` against them, and walls along the normals at its boundary. Where moved faces part at a
/// crease, `corners` closes the gap. The faces on the sheet and those moved from it keep its faces'
/// names, the walls are `<feature>.side` and the rounds `<feature>.round`.
pub fn thicken(
    sheet: &Brep,
    front: f64,
    back: f64,
    corners: Corners,
    feature: &str,
) -> Result<Brep> {
    twins::thicken(&Ctx::NONE, sheet, front, back, corners, feature)
}

/// `sheet` moved `distance` along its normals, against them when negative, keeping its front.
/// Moved faces keep their names and order, with any pieces of one face together. Where they
/// part, the rounds of a [rounded thicken](Corners::Rounded) follow them as `<feature>.round`.
/// Where they overlap, they end where they meet. A move that loses a face is invalid.
pub fn offset(sheet: &Brep, distance: f64, feature: &str) -> Result<Brep> {
    twins::offset(&Ctx::NONE, sheet, distance, feature)
}

/// The functions of [`crate::ctx::sheet`] that poll as they go.
pub(crate) mod twins {
    use super::Corners;
    use crate::{
        Result,
        ctx::{Ctx, Stage},
        topo::Brep,
    };

    /// [`crate::sheet::offset`], under `ctx`. It reports [`Stage::Offsetting`].
    pub fn offset(ctx: &Ctx, sheet: &Brep, distance: f64, feature: &str) -> Result<Brep> {
        ctx.poll()?;
        ctx.enter(Stage::Offsetting, None);
        let inner = ctx.clone_without_progress();
        ctx.finish(super::offset_in(&inner, sheet, distance, feature))
    }

    /// [`crate::sheet::thicken`], under `ctx`. It reports
    /// [`Stage::Offsetting`](crate::ctx::Stage::Offsetting), and runs its booleans under the same
    /// context without progress of their own.
    pub fn thicken(
        ctx: &Ctx,
        sheet: &Brep,
        front: f64,
        back: f64,
        corners: Corners,
        feature: &str,
    ) -> Result<Brep> {
        ctx.poll()?;
        ctx.enter(Stage::Offsetting, None);
        let inner = ctx.clone_without_progress();
        ctx.finish(super::thicken_in(
            &inner, sheet, front, back, corners, feature,
        ))
    }
}

/// [`thicken`] under `ctx`, which its booleans poll; it records no progress.
fn thicken_in(
    ctx: &Ctx,
    sheet: &Brep,
    front: f64,
    back: f64,
    corners: Corners,
    feature: &str,
) -> Result<Brep> {
    if !(front >= 0.0 && back >= 0.0 && (front + back).is_finite()) {
        return invalid("a sheet's thickness on each side must be finite and at least zero");
    }
    if front.max(back) <= tol::LINEAR {
        return invalid("a thickened sheet needs one side thicker than the tolerance");
    }
    valid_sheet(sheet)?;
    // A gap the sheet's tolerances close stays open in the pieces built from its edges.
    let side = |s: &Brep, d| {
        one_side(ctx, s, d, corners, feature).map_err(|e| match e {
            Error::InvalidInput(_) if sheet.has_tolerances() => {
                Error::Unsupported(format!("a sheet with gaps within tolerance: {e}"))
            }
            e => e,
        })
    };
    let mut parts = Vec::new();
    if front > tol::LINEAR {
        parts.push(side(sheet, front)?);
    }
    if back > tol::LINEAR {
        ctx.poll()?;
        parts.push(side(&flipped(sheet)?, back)?);
    }
    match &parts[..] {
        [a, b] => boolean::twins::union_in(ctx, a, b),
        _ => Ok(parts.pop().expect("one side is thicker than the tolerance")),
    }
}

fn valid_sheet(sheet: &Brep) -> Result<()> {
    if sheet.face_count() == 0 || sheet.solid_ids().next().is_some() {
        return invalid("a sheet needs faces in no solid");
    }
    let issues = check::check_sheet(sheet);
    if !issues.is_empty() {
        let issues: Vec<String> = issues.into_iter().map(|i| i.message).collect();
        return invalid(format!("an invalid sheet: {}", issues.join("; ")));
    }
    Ok(())
}

fn offset_in(ctx: &Ctx, sheet: &Brep, distance: f64, feature: &str) -> Result<Brep> {
    if !distance.is_finite() || distance.abs() <= tol::LINEAR {
        return invalid("a sheet offset must be finite and exceed the tolerance in magnitude");
    }
    valid_sheet(sheet)?;
    let back = distance < 0.0;
    let turned = if back { flipped(sheet)? } else { sheet.clone() };
    let d = distance.abs();
    let (mut solid, sources) = front(ctx, &turned, d, feature)?;
    let mut moved = vec![Vec::new(); sheet.face_count()];
    let mut rounds = Vec::new();
    for (g, source) in solid.face_ids().zip(&sources) {
        match *source {
            Source::Moved(f) => {
                moved[f.index()].push(g);
                solid.set_face_names(g, turned.face(f).names.clone());
            }
            Source::Round => rounds.push(g),
            _ => {}
        }
    }
    // The union joins moved faces on one surface across the edge their sheet faces share, so
    // where it joined a face's offset to a neighbor's, points of that edge, moved, lie inside the
    // joined face.
    let joins: Vec<_> = solid
        .face_ids()
        .filter(|g| matches!(sources[g.index()], Source::Moved(_)))
        .map(|g| (g, boolean::face_domain(&solid, g)))
        .collect();
    for f in turned.face_ids() {
        let face = turned.face(f);
        let shared = face.loops.iter().flat_map(|&lp| &turned.lp(lp).coedges);
        let shared = shared.filter(|&&c| {
            turned.partner(c).is_some_and(|other| {
                let h = turned.coedge_face(other);
                h != f && boolean::same_domain(&turned.face(h).surface, &face.surface)
            })
        });
        let points = shared.filter_map(|&c| {
            let edge = turned.edge(turned.coedge(c).edge);
            let ((lo, hi), curve) = (edge.range, edge.curve.as_ref()?);
            Some((1..16).map(move |i| curve.eval(lo + (hi - lo) * f64::from(i) / 16.0)))
        });
        let joined: Vec<FaceId> = points
            .flatten()
            .flat_map(|q| {
                let uv = face.surface.project(q);
                let n = face.surface.normal(uv.x, uv.y);
                let n = if face.reversed { -n } else { n };
                let p = q + n * d;
                joins
                    .iter()
                    .filter(move |(_, joined)| matches!(joined.locate(p), Where::Inside(_)))
                    .map(|&(g, _)| g)
            })
            .collect();
        if moved[f.index()].is_empty() && joined.is_empty() {
            return invalid("the offset leaves nothing of a sheet face");
        }
        for g in joined {
            let names = solid.face(g).names.union(&face.names).cloned().collect();
            solid.set_face_names(g, names);
        }
    }
    let faces: Vec<_> = moved.into_iter().flatten().chain(rounds).collect();
    let mut kept: Vec<VertexId> = faces
        .iter()
        .flat_map(|&g| &solid.face(g).loops)
        .flat_map(|&lp| &solid.lp(lp).coedges)
        .flat_map(|&c| {
            let edge = solid.edge(solid.coedge(c).edge);
            [edge.start, edge.end]
        })
        .collect();
    // A vertex loop holds a point inside its face. The point moves along the face's normal there,
    // and stays where it lands inside a moved face or on its seam, unless a vertex kept already
    // is there.
    for f in turned.face_ids() {
        let face = turned.face(f);
        for &lp in face.loops.iter().filter(|&&lp| turned.is_vertex_loop(lp)) {
            let c = turned.lp(lp).coedges[0];
            let edge = turned.edge(turned.coedge(c).edge);
            let q = turned.vertex(edge.start).point;
            let uv = turned.coedge_uvs(c, &[edge.range.0])[0];
            let n = face.surface.normal(uv.x, uv.y);
            let n = if face.reversed { -n } else { n };
            let p = q + n * d;
            let held = joins.iter().find_map(|(g, joined)| match joined.locate(p) {
                Where::Inside(uv) => Some((*g, uv)),
                Where::Boundary if joined.boundary_at(p) == Some(OnBoundary::Seam) => {
                    let uv = joined.surface.project(p);
                    joined.images(uv).first().map(|&uv| (*g, uv))
                }
                _ => None,
            });
            let taken = kept
                .iter()
                .any(|&w| tol::within(p.dist(solid.vertex(w).point), solid.vertex_tolerance(w), p));
            if let Some((g, uv)) = held
                && !taken
            {
                let v = solid.add_vertex(p);
                kept.push(v);
                let edge = solid.add_degenerate_edge(v, (0.0, 1.0));
                let pcurve = PCurve::Affine {
                    origin: uv,
                    dir: Vec2::ZERO,
                };
                solid.add_loop(
                    g,
                    vec![CoedgeSpec {
                        edge,
                        reversed: false,
                        pcurve,
                    }],
                );
            }
        }
    }
    copied(&solid, &faces, back)
}

/// `sheet` thickened `d` to its front. Rounded, the points within `d` of it on that side. Sharp,
/// the sheet's faces moved `d` out of the solid of the points within `d` of it on its back, whose
/// faces beside the sheet's boundary lie along the sheet's normals there: that solid with them
/// moved, less it. The two differ only at a crease or a cone's apex the front turns convex at, so
/// with neither the sharp side is built as the rounded one, and by moving the faces where the
/// rounded one is not built, as at a concave crease closing to an acute wedge along a curve. With
/// no such crease, the point the moved cone runs on to past such an apex is not built.
fn one_side(ctx: &Ctx, sheet: &Brep, d: f64, corners: Corners, feature: &str) -> Result<Brep> {
    match corners {
        Corners::Rounded => Ok(front(ctx, sheet, d, feature)?.0),
        Corners::Sharp if convex_edges(sheet)?.is_empty() => {
            if !apexes(sheet, d)?.is_empty() {
                return Err(Error::Unsupported(
                    "sharp corners of a sheet at a cone's apex its front turns convex at".into(),
                ));
            }
            match front(ctx, sheet, d, feature) {
                Err(Error::Unsupported(_)) => moved(ctx, sheet, d, feature),
                built => Ok(built?.0),
            }
        }
        Corners::Sharp => moved(ctx, sheet, d, feature),
    }
}

/// `sheet` thickened `d` to its front with sharp corners: its faces moved `d` out of the solid of
/// the points within `d` of it on its back.
fn moved(ctx: &Ctx, sheet: &Brep, d: f64, feature: &str) -> Result<Brep> {
    // A face moved past its tube's center turns inside out: moved, it no longer bounds what the
    // sweep past the center fills.
    for f in sheet.face_ids() {
        let face = sheet.face(f);
        let radius = match &face.surface {
            Surface::Cylinder(c) => c.radius,
            Surface::Torus(t) => t.minor,
            _ => continue,
        };
        if face.reversed && d > radius + tol::LINEAR {
            return Err(Error::Unsupported(
                "sharp corners of a sheet with a face thickened past its tube's center".into(),
            ));
        }
    }
    let (behind, sources) = front(ctx, &flipped(sheet)?, d, feature)?;
    let faces: Vec<FaceId> = behind
        .face_ids()
        .filter(|&g| matches!(sources[g.index()], Source::OnSheet))
        .collect();
    if faces.is_empty() {
        return Err(Error::Unsupported(
            "a sheet whose faces the solid behind it lost".into(),
        ));
    }
    // A surface with no exact offset is moved onto one fitted over its face's parameters
    // with a margin; where the sharp corner carries the moved face further than that, or
    // past the end of a B-spline surface's domain, the move fails. That is the limit of
    // the fit, not a fault in the sheet, and is refused as unsupported.
    edit::thicken_in(ctx, &behind, &faces, d).map_err(|e| match e {
        Error::InvalidInput(_) | Error::InvalidResult(_) if fitted(sheet) => {
            Error::Unsupported(format!(
                "sharp corners of a sheet with a face whose offset is fitted, where its \
                 moved face is not built: {e}"
            ))
        }
        e => e,
    })
}

/// Whether a face of `sheet` lies on a surface with no exact offset of its own kind, whose offset
/// [`edit::thicken`] fits.
fn fitted(sheet: &Brep) -> bool {
    sheet.face_ids().any(|f| {
        matches!(
            edit::tweak::offset_surface(&sheet.face(f).surface, 1.0),
            Err(Error::Unsupported(_))
        )
    })
}
