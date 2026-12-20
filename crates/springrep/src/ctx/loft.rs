//! The functions of [`crate::loft`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{
    Result,
    ctx::Ctx,
    loft::{Guide, LoftOptions, Section},
    math::Point3,
    topo::Brep,
};

/// [`crate::loft::loft_developable`], under `ctx`.
pub fn loft_developable(ctx: &Ctx, sections: &[Section], feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::loft::loft_developable(sections, feature))
}

/// [`crate::loft::loft_guided`], under `ctx`.
pub fn loft_guided(
    ctx: &Ctx,
    sections: &[Section],
    guides: &[Guide],
    apex: Option<Point3>,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::loft::loft_guided(sections, guides, apex, feature))
}

/// [`crate::loft::loft`], under `ctx`.
pub fn loft(ctx: &Ctx, sections: &[Section], ruled: bool, feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::loft::loft(sections, ruled, feature))
}

/// [`crate::loft::loft_to_point`], under `ctx`.
pub fn loft_to_point(
    ctx: &Ctx,
    sections: &[Section],
    apex: Point3,
    ruled: bool,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::loft::loft_to_point(sections, apex, ruled, feature))
}

/// [`crate::loft::loft_with`], under `ctx`.
pub fn loft_with(
    ctx: &Ctx,
    sections: &[Section],
    apex: Option<Point3>,
    ruled: bool,
    options: &LoftOptions,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::loft::loft_with(
        sections, apex, ruled, options, feature,
    ))
}
