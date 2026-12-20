//! The functions of [`crate::tol`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{Result, ctx::Ctx};

/// [`crate::tol::param`], under `ctx`.
pub fn param(ctx: &Ctx, speed: f64) -> Result<f64> {
    ctx.poll()?;
    ctx.finish(Ok(crate::tol::param(speed)))
}

/// [`crate::tol::between`], under `ctx`.
pub fn between(ctx: &Ctx, a: f64, b: f64) -> Result<f64> {
    ctx.poll()?;
    ctx.finish(Ok(crate::tol::between(a, b)))
}

/// [`crate::tol::within`], under `ctx`.
pub fn within(ctx: &Ctx, d: f64, t: f64, at: crate::math::Point3) -> Result<bool> {
    ctx.poll()?;
    ctx.finish(Ok(crate::tol::within(d, t, at)))
}
