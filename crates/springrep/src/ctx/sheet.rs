//! The functions of [`crate::sheet`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Thickening and offsetting report [`Stage::Offsetting`](super::Stage::Offsetting) and poll
//! within their booleans. The other functions poll before they start.

pub use crate::sheet::twins::*;

use crate::{
    Result,
    ctx::Ctx,
    math::{Frame, Point3, Vec3},
    profile::NamedSegment,
    sew::Span,
    topo::{Brep, FaceId},
};

/// [`crate::sheet::from_faces`], under `ctx`.
pub fn from_faces(ctx: &Ctx, s: &Brep, faces: &[FaceId]) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::from_faces(s, faces))
}

/// [`crate::sheet::from_faces_of`], under `ctx`.
pub fn from_faces_of(ctx: &Ctx, faces: &[(&Brep, FaceId)], tolerance: Option<f64>) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::from_faces_of(faces, tolerance))
}

/// [`crate::sheet::flipped`], under `ctx`.
pub fn flipped(ctx: &Ctx, sheet: &Brep) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::flipped(sheet))
}

/// [`crate::sheet::fill`], under `ctx`.
pub fn fill(ctx: &Ctx, boundary: &[Span], feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::fill(boundary, feature))
}

/// [`crate::sheet::extrude`], under `ctx`.
pub fn extrude(
    ctx: &Ctx,
    run: &[NamedSegment],
    frame: &Frame,
    distance: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::extrude(run, frame, distance, feature))
}

/// [`crate::sheet::revolve`], under `ctx`.
pub fn revolve(
    ctx: &Ctx,
    run: &[NamedSegment],
    frame: &Frame,
    origin: Point3,
    dir: Vec3,
    angle: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sheet::revolve(
        run, frame, origin, dir, angle, feature,
    ))
}
