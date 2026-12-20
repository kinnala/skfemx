//! The functions of [`crate::distance`], with a [`Ctx`] first. Each polls before it starts and
//! marks its context done when it returns.

use crate::{
    Result,
    ctx::Ctx,
    distance::{Closest, Selection},
    topo::Brep,
};

/// [`crate::distance::closest`], under `ctx`.
pub fn closest(ctx: &Ctx, a: &Brep, sa: &Selection, b: &Brep, sb: &Selection) -> Result<Closest> {
    ctx.poll()?;
    ctx.finish(crate::distance::closest(a, sa, b, sb))
}
