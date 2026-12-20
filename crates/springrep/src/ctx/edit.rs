//! The functions of [`crate::edit`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Offsetting, moving faces and thickening report
//! [`Stage::Offsetting`](super::Stage::Offsetting), and deleting faces
//! [`Stage::Deleting`](super::Stage::Deleting); they poll as they go, within the booleans they
//! run. The other functions poll before they start.

pub use crate::edit::twins::*;

use crate::{
    Result,
    ctx::Ctx,
    edit::{Affine, Wall},
    geom::Surface,
    math::{Frame, Transform, Vec3},
    topo::{Brep, FaceId},
};

/// [`crate::edit::shell`], under `ctx`.
pub fn shell(
    ctx: &Ctx,
    s: &Brep,
    open: &[FaceId],
    thickness: f64,
    wall: Wall,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::shell(s, open, thickness, wall, feature))
}

/// [`crate::edit::affine`], under `ctx`.
pub fn affine(ctx: &Ctx, b: &Brep, a: &Affine) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::affine(b, a))
}

/// [`crate::edit::draft_parted`], under `ctx`.
pub fn draft_parted(
    ctx: &Ctx,
    b: &Brep,
    faces: &[FaceId],
    parting: &Frame,
    angle: f64,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::draft_parted(b, faces, parting, angle))
}

/// [`crate::edit::shell_rounded`], under `ctx`.
pub fn shell_rounded(
    ctx: &Ctx,
    s: &Brep,
    open: &[FaceId],
    thickness: f64,
    wall: Wall,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::shell_rounded(
        s, open, thickness, wall, feature,
    ))
}

/// [`crate::edit::draft`], under `ctx`.
pub fn draft(ctx: &Ctx, b: &Brep, faces: &[FaceId], neutral: &Frame, angle: f64) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::draft(b, faces, neutral, angle))
}

/// [`crate::edit::draft_faces`], under `ctx`.
pub fn draft_faces(
    ctx: &Ctx,
    b: &Brep,
    hinged: &[(FaceId, Frame)],
    pull: Vec3,
    angle: f64,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::draft_faces(b, hinged, pull, angle))
}

/// [`crate::edit::move_faces`], under `ctx`.
#[allow(clippy::disallowed_types)]
pub fn move_faces(
    ctx: &Ctx,
    b: &Brep,
    moved: &std::collections::HashMap<FaceId, Surface>,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::move_faces(b, moved))
}

/// [`crate::edit::move_faces_by`], under `ctx`.
pub fn move_faces_by(ctx: &Ctx, b: &Brep, faces: &[FaceId], motion: &Transform) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::edit::move_faces_by(b, faces, motion))
}
