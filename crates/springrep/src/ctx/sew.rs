//! The functions of [`crate::sew`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Sewing polls as it goes. The other functions poll before they start.

pub use crate::sew::twins::*;

use crate::{Result, ctx::Ctx, geom::NurbsSurface, sew::Span};

/// [`crate::sew::coons`], under `ctx`.
pub fn coons(ctx: &Ctx, boundary: &[Span; 4]) -> Result<NurbsSurface> {
    ctx.poll()?;
    ctx.finish(crate::sew::coons(boundary))
}
