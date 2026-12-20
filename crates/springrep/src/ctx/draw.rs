//! The functions of [`crate::draw`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{
    Result,
    ctx::Ctx,
    draw::{Drawing, Piece},
    math::Vec3,
    topo::Brep,
};

/// [`crate::draw::hidden_lines`], under `ctx`.
pub fn hidden_lines(ctx: &Ctx, b: &Brep, direction: Vec3, tolerance: f64) -> Result<Drawing> {
    ctx.poll()?;
    ctx.finish(crate::draw::hidden_lines(b, direction, tolerance))
}

/// [`crate::draw::scene`], under `ctx`. The bodies may touch but must not intersect: union
/// intersecting bodies first.
pub fn scene(
    ctx: &Ctx,
    bodies: &[&Brep],
    direction: Vec3,
    tolerance: f64,
    smooth: bool,
) -> Result<Vec<Piece>> {
    ctx.poll()?;
    ctx.finish(crate::draw::scene_in(
        ctx, bodies, direction, tolerance, smooth,
    ))
}
