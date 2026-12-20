//! The slab of a sheet face on a surface whose slab is not built by sweeping a profile: a surface
//! of revolution, a ruled surface or a B-spline surface. It is sewn from the face, the face moved
//! along its normal and the walls its edges sweep.

use super::near::plane_fixed;
use crate::{
    edit::tweak::{face_box, fit_offset_curve, offset_fitted},
    error::{Error, Result},
    geom::{Curve, Line, Ruled, Surface},
    math::{Point3, Vec3},
    sew::{Piece, Span, sew},
    tol,
    topo::{Brep, CoedgeId, FaceId},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(why.to_string()))
}

/// The solid sheet face `f` sweeps moving `d` along its outward normal, sewn from three kinds of
/// piece (Rossignac and Requicha 1986, the slab of a face):
///
/// - the face itself;
/// - the face moved `d`, on its surface's offset fitted over the face's parameter box to within a
///   tenth of the tolerance ([`offset_fitted`]), which refuses an offset past a radius of
///   curvature: none of these surfaces has an exact offset of its own kind;
/// - for each edge, the wall it sweeps, `c(t) + s·n(c(t))` for `s` from 0 to `d`: ruled between the
///   edge's curve and its offset curve, fitted alike ([`fit_offset_curve`]) and run in the edge's
///   own parameter so the rulings lie along the normals. A straight edge along which the surface
///   keeps its tangent plane ([`plane_fixed`]) moves along one normal to a straight edge, and its
///   wall is a flat rectangle.
///
/// A seam bounds each face twice and sweeps no wall. A pole is refused, as is a slab whose
/// pieces do not sew into a valid solid.
pub(super) fn sewn_slab(sheet: &Brep, f: FaceId, d: f64, feature: &str) -> Result<Brep> {
    let face = sheet.face(f);
    let surface = &face.surface;
    let natural = if face.reversed { -d } else { d };
    let moved = offset_fitted(surface, natural, face_box(sheet, f))?;
    let mut base = Vec::new();
    let mut top = Vec::new();
    let mut walls = Vec::new();
    for &lp in &face.loops {
        let (mut below, mut above) = (Vec::new(), Vec::new());
        for &c in &sheet.lp(lp).coedges {
            let co = sheet.coedge(c);
            let x = sheet.edge(co.edge);
            let Some(curve) = &x.curve else {
                return unsupported(&format!(
                    "the slab of {} face with a pole",
                    surface.a_kind()
                ));
            };
            let (lo, hi) = x.range;
            let moved_curve = offset_curve(sheet, c, curve, (lo, hi), d)?;
            let (t0, t1) = if co.reversed { (hi, lo) } else { (lo, hi) };
            if sheet
                .partner(c)
                .is_none_or(|other| sheet.coedge_face(other) != f)
            {
                walls.push(offset_wall(curve, &moved_curve, (lo, hi), co.reversed)?);
            }
            below.push(Span::new(curve.clone(), t0, t1));
            above.push(Span::new(moved_curve, t0, t1));
        }
        base.push(below);
        top.push(above);
    }
    let mut pieces = vec![
        Piece::bounded(surface.clone(), base, "face"),
        Piece::bounded(moved, top, "moved"),
    ];
    pieces.extend(walls);
    // The pieces meet where they were built to; where they do not, the fit has failed them.
    sew(&pieces, tol::LINEAR, feature).map_err(|e| match e {
        Error::InvalidInput(_) | Error::InvalidResult(_) => Error::Unsupported(format!(
            "the slab of {} face, whose sewn pieces do not close: {e}",
            surface.a_kind()
        )),
        e => e,
    })
}

pub(super) fn offset_wall(
    curve: &Curve,
    moved: &Curve,
    range: (f64, f64),
    reversed: bool,
) -> Result<Piece> {
    let (t0, t1) = if reversed { (range.1, range.0) } else { range };
    let wall = vec![
        Span::new(curve.clone(), t0, t1),
        Span::line(curve.eval(t1), moved.eval(t1))?,
        Span::new(moved.clone(), t1, t0),
        Span::line(moved.eval(t0), curve.eval(t0))?,
    ];
    if matches!(moved, Curve::Line(_)) {
        return Piece::planar(vec![wall], "side");
    }
    Ok(Piece::bounded(
        Surface::Ruled(Box::new(Ruled {
            a: curve.clone(),
            a_range: range,
            b: moved.clone(),
            b_range: range,
        })),
        vec![wall],
        "side",
    ))
}

pub(super) fn coedge_normal(sheet: &Brep, c: CoedgeId, t: f64) -> Vec3 {
    let face = sheet.face(sheet.coedge_face(c));
    let uv = sheet.coedge_uvs(c, &[t])[0];
    let n = face.surface.normal(uv.x, uv.y);
    if face.reversed { -n } else { n }
}

/// Edge `curve` of coedge `c` over `range` moved `d` along its face's outward normal at each of
/// its points, the normal taken where the coedge lies in the face's parameters: a line moved along
/// its one normal where the face's surface keeps its tangent plane along it, otherwise the moved
/// points fitted by a cubic in the edge's own parameter.
pub(super) fn offset_curve(
    sheet: &Brep,
    c: CoedgeId,
    curve: &Curve,
    range: (f64, f64),
    d: f64,
) -> Result<Curve> {
    let surface = &sheet.face(sheet.coedge_face(c)).surface;
    let outward = |t| coedge_normal(sheet, c, t);
    let (p0, p1) = (curve.eval(range.0), curve.eval(range.1));
    if let Curve::Line(l) = curve {
        let n = outward(range.0);
        if plane_fixed(surface, p0, p1, n) {
            return Ok(Curve::Line(Line {
                origin: l.origin + n * d,
                dir: l.dir,
            }));
        }
    }
    let at = |t: f64| -> Point3 { curve.eval(t) + outward(t) * d };
    let fit = fit_offset_curve(
        &at,
        range,
        curve.period(),
        &curve.breakpoints(range.0, range.1),
    )?;
    Ok(Curve::BSpline(fit))
}
