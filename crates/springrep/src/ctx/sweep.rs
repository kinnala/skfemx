//! The functions of [`crate::sweep`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Sweeping a solid reports [`Stage::Sweeping`](super::Stage::Sweeping) and polls as it goes,
//! within the booleans it runs. The other functions poll before they start.

pub use crate::sweep::twins::*;

use crate::{
    Result,
    ctx::Ctx,
    geom::Curve,
    math::{Frame, Point3, Vec3},
    profile::Profile,
    sweep::{Helix, Leg, Meet, SweepOptions},
    topo::Brep,
};

/// [`crate::sweep::along`], under `ctx`.
pub fn along(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    legs: &[Leg],
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::along(profile, frame, legs, feature))
}

/// [`crate::sweep::extrude`], under `ctx`.
pub fn extrude(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    distance: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::extrude(profile, frame, distance, feature))
}

/// [`crate::sweep::revolve`], under `ctx`.
pub fn revolve(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    origin: Point3,
    dir: Vec3,
    angle: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::revolve(
        profile, frame, origin, dir, angle, feature,
    ))
}

/// [`crate::sweep::along_curve`], under `ctx`.
pub fn along_curve(
    ctx: &Ctx,
    profile: &Profile,
    sketch: &Frame,
    path: &Curve,
    range: (f64, f64),
    twist: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::along_curve(
        profile, sketch, path, range, twist, feature,
    ))
}

/// [`crate::sweep::along_curve_with`], under `ctx`.
pub fn along_curve_with(
    ctx: &Ctx,
    profile: &Profile,
    sketch: &Frame,
    path: &Curve,
    range: (f64, f64),
    options: &SweepOptions,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::along_curve_with(
        profile, sketch, path, range, options, feature,
    ))
}

/// [`crate::sweep::helix`], under `ctx`.
pub fn helix(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    screw: &Helix,
    angle: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::helix(profile, frame, screw, angle, feature))
}

/// [`crate::sweep::extrude_to_next`], under `ctx`.
pub fn extrude_to_next(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    backward: bool,
    target: &Brep,
    meet: Meet,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::extrude_to_next(
        profile, frame, backward, target, meet, feature,
    ))
}

/// [`crate::sweep::revolve_to_next`], under `ctx`.
#[allow(clippy::too_many_arguments)]
pub fn revolve_to_next(
    ctx: &Ctx,
    profile: &Profile,
    frame: &Frame,
    origin: Point3,
    dir: Vec3,
    target: &Brep,
    meet: Meet,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::sweep::revolve_to_next(
        profile, frame, origin, dir, target, meet, feature,
    ))
}
