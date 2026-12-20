//! The functions of [`crate::ctx::edit`] that poll as they go: offsets and thickening, with a
//! [`Ctx`] first. Each reports [`Stage::Offsetting`], and runs its booleans under the same context
//! without progress of their own, so a cancel stops it within the boolean it is in.

pub use super::delete::twins::delete_faces;

use super::tweak;
use crate::{
    Result,
    ctx::{Ctx, Stage},
    topo::{Brep, FaceId},
};

/// [`crate::edit::offset`], under `ctx`.
pub fn offset(ctx: &Ctx, s: &Brep, distance: f64, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Offsetting, None);
    ctx.finish(super::offset_in(
        &ctx.clone_without_progress(),
        s,
        distance,
        feature,
    ))
}

/// [`crate::edit::offset_faces`], under `ctx`.
#[allow(clippy::disallowed_types)]
pub fn offset_faces(
    ctx: &Ctx,
    b: &Brep,
    by: &std::collections::HashMap<FaceId, f64>,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Offsetting, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(tweak::offset_faces_closing(&inner, b, &tweak::fixed(by)).map(|(out, _)| out))
}

/// [`crate::edit::thicken`], under `ctx`.
pub fn thicken(ctx: &Ctx, s: &Brep, faces: &[FaceId], thickness: f64) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Offsetting, None);
    ctx.finish(super::thicken_in(
        &ctx.clone_without_progress(),
        s,
        faces,
        thickness,
    ))
}
