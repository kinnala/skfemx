//! The functions of [`crate::mesh`], with a [`Ctx`] first, each marking its context done when it
//! returns.
//!
//! Tessellating reports [`Stage::Meshing`](super::Stage::Meshing), counting faces, and polls
//! before each. The other functions are quick, and poll before they start.

pub use crate::mesh::twins::*;

use crate::{
    Result,
    ctx::Ctx,
    geom::Curve,
    math::Point3,
    mesh::{Mesh, MeshOptions, MeshReport},
    topo::{Brep, SolidId},
};

/// [`crate::mesh::edge_params`], under `ctx`.
pub fn edge_params(
    ctx: &Ctx,
    curve: &Curve,
    t0: f64,
    t1: f64,
    opt: &MeshOptions,
) -> Result<Vec<f64>> {
    ctx.poll()?;
    ctx.finish(Ok(crate::mesh::edge_params(curve, t0, t1, opt)))
}

/// [`crate::mesh::report`], under `ctx`.
pub fn report(ctx: &Ctx, b: &Brep, mesh: &Mesh, solid: SolidId) -> Result<MeshReport> {
    ctx.poll()?;
    ctx.finish(Ok(crate::mesh::report(b, mesh, solid)))
}

/// [`crate::mesh::solid`], under `ctx`.
pub fn solid(ctx: &Ctx, positions: &[Point3], triangles: &[[u32; 3]]) -> Result<Brep> {
    ctx.poll()?;
    ctx.finish(crate::mesh::solid(positions, triangles))
}

/// The functions of [`crate::mesh::display`], with a [`Ctx`] first.
pub mod display {
    use crate::{
        Result,
        ctx::Ctx,
        mesh::display::{Display, DisplayOptions, Face},
        topo::Brep,
    };

    /// [`crate::mesh::display::display`], under `ctx`.
    pub fn display(ctx: &Ctx, b: &Brep) -> Result<Display> {
        ctx.poll()?;
        ctx.finish(crate::mesh::display::display(b))
    }

    /// [`crate::mesh::display::display_within`], under `ctx`.
    pub fn display_within(ctx: &Ctx, b: &Brep, linear: f64, edge_linear: f64) -> Result<Display> {
        ctx.poll()?;
        ctx.finish(crate::mesh::display::display_within(b, linear, edge_linear))
    }

    /// [`crate::mesh::display::display_with`], under `ctx`.
    pub fn display_with(ctx: &Ctx, b: &Brep, options: &DisplayOptions) -> Result<Display> {
        ctx.poll()?;
        ctx.finish(crate::mesh::display::display_with(b, options))
    }

    /// [`crate::mesh::display::glb`], under `ctx`.
    pub fn glb(ctx: &Ctx, faces: &[Face], colors: Option<&[String]>) -> Result<Vec<u8>> {
        ctx.poll()?;
        ctx.finish(Ok(crate::mesh::display::glb(faces, colors)))
    }

    /// [`crate::mesh::display::glb_with_edges`], under `ctx`.
    pub fn glb_with_edges(ctx: &Ctx, d: &Display, colors: Option<&[String]>) -> Result<Vec<u8>> {
        ctx.poll()?;
        ctx.finish(Ok(crate::mesh::display::glb_with_edges(d, colors)))
    }
}
