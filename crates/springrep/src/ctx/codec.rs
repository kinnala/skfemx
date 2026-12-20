//! The functions of [`crate::codec`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{Result, ctx::Ctx, topo::Brep};

/// [`crate::codec::to_bytes`], under `ctx`.
pub fn to_bytes(ctx: &Ctx, solids: &[Brep]) -> Result<Vec<u8>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::codec::to_bytes(solids)))
}

/// [`crate::codec::from_bytes`], under `ctx`.
pub fn from_bytes(ctx: &Ctx, bytes: &[u8]) -> Result<Option<Vec<Brep>>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::codec::from_bytes(bytes)))
}
