//! The functions of [`crate::primitive`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{
    Result,
    ctx::Ctx,
    math::{Frame, Vec3},
    topo::Brep,
};

/// [`crate::primitive::block`], under `ctx`.
pub fn block(ctx: &Ctx, frame: &Frame, size: Vec3, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::block(frame, size, feature))
}

/// [`crate::primitive::cylinder`], under `ctx`.
pub fn cylinder(ctx: &Ctx, frame: &Frame, radius: f64, height: f64, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::cylinder(frame, radius, height, feature))
}

/// [`crate::primitive::sphere`], under `ctx`.
pub fn sphere(ctx: &Ctx, frame: &Frame, radius: f64, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::sphere(frame, radius, feature))
}

/// [`crate::primitive::ellipsoid`], under `ctx`.
pub fn ellipsoid(ctx: &Ctx, frame: &Frame, radii: Vec3, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::ellipsoid(frame, radii, feature))
}

/// [`crate::primitive::torus`], under `ctx`.
pub fn torus(ctx: &Ctx, frame: &Frame, major: f64, minor: f64, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::torus(frame, major, minor, feature))
}

/// [`crate::primitive::horn_torus`], under `ctx`.
pub fn horn_torus(ctx: &Ctx, frame: &Frame, radius: f64, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::horn_torus(frame, radius, feature))
}

/// [`crate::primitive::spindle_torus`], under `ctx`.
pub fn spindle_torus(
    ctx: &Ctx,
    frame: &Frame,
    major: f64,
    minor: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::spindle_torus(
        frame, major, minor, feature,
    ))
}

/// [`crate::primitive::cone`], under `ctx`.
pub fn cone(
    ctx: &Ctx,
    frame: &Frame,
    bottom: f64,
    top: f64,
    height: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::cone(frame, bottom, top, height, feature))
}

/// [`crate::primitive::slab`], under `ctx`.
pub fn slab(
    ctx: &Ctx,
    frame: &Frame,
    size: [f64; 2],
    knots: (&[f64], &[f64]),
    heights: &[Vec<f64>],
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::primitive::slab(frame, size, knots, heights, feature))
}
