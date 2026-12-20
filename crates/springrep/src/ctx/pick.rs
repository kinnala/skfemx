//! The functions of [`crate::pick`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use std::collections::BTreeSet;

use crate::{
    Result,
    blend::EdgeName,
    ctx::Ctx,
    topo::{Brep, EdgeId, FaceId},
};

/// [`crate::pick::faces_named`], under `ctx`.
pub fn faces_named(ctx: &Ctx, body: &Brep, name: &str) -> Result<BTreeSet<FaceId>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::pick::faces_named(body, name)))
}

/// [`crate::pick::convex_edges`], under `ctx`.
pub fn convex_edges(ctx: &Ctx, b: &Brep) -> Result<Vec<EdgeId>> {
    ctx.poll()?;
    ctx.finish(crate::pick::convex_edges(b))
}

/// [`crate::pick::edges_named`], under `ctx`.
pub fn edges_named(ctx: &Ctx, body: &Brep, pair: &EdgeName) -> Result<Vec<EdgeId>> {
    ctx.poll()?;
    ctx.finish(crate::pick::edges_named(body, pair))
}
