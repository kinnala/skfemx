//! The functions of [`crate::overlap`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{
    Result,
    ctx::Ctx,
    math::{Transform, Vec3},
    overlap::{Body, Meeting, Overlap, Sweep},
    topo::Brep,
};

/// [`crate::overlap::overlap`], under `ctx`.
pub fn overlap(ctx: &Ctx, a: &Body, b: &Body, rel: &Transform) -> Result<Overlap> {
    ctx.poll()?;
    ctx.finish(crate::overlap::overlap(a, b, rel))
}

/// [`crate::overlap::meeting`], under `ctx`.
pub fn meeting(ctx: &Ctx, a: &Body, b: &Body, rel: &Transform) -> Result<Meeting> {
    ctx.poll()?;
    ctx.finish(crate::overlap::meeting(a, b, rel))
}

/// [`crate::overlap::between`], under `ctx`.
pub fn between(ctx: &Ctx, a: &Brep, b: &Brep) -> Result<Meeting> {
    ctx.poll()?;
    ctx.finish(crate::overlap::between(a, b))
}

/// [`crate::overlap::swept_contact`], under `ctx`.
pub fn swept_contact(ctx: &Ctx, a: &Body, b: &Body, d: Vec3, how: &Sweep) -> Result<Option<f64>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::overlap::swept_contact(a, b, d, how)))
}

/// [`crate::overlap::swept_contacts`], under `ctx`.
pub fn swept_contacts(
    ctx: &Ctx,
    moving: &[&Body],
    fixed: &[&Body],
    d: Vec3,
    how: &Sweep,
) -> Result<Vec<Option<f64>>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::overlap::swept_contacts(moving, fixed, d, how)))
}
