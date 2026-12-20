//! The functions of [`crate::probe`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Finding thin places reports [`Stage::Meshing`](super::Stage::Meshing), then
//! [`Stage::Probing`](super::Stage::Probing), and polls as it goes. The other functions poll before
//! they start.

pub use crate::probe::twins::*;

use crate::{Result, ctx::Ctx, probe::Narrow, topo::Brep};

/// [`crate::probe::narrow_faces`], under `ctx`.
pub fn narrow_faces(ctx: &Ctx, b: &Brep, below: f64) -> Result<Vec<Narrow>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::probe::narrow_faces(b, below)))
}
