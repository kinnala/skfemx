//! The functions of [`crate::ctx::blend`]: every blend, with a [`Ctx`] first. Each reports
//! [`Stage::Blending`](crate::ctx::Stage::Blending), and runs its rolling-ball fits and booleans
//! under the same context without progress of their own.

use super::{ChamferOptions, ChamferSize, Corner, EdgeName, Edges, FilletOptions, Radius, Rims};
use crate::{
    Result,
    ctx::{Ctx, Stage},
    math::{Point3, Vec2},
    topo::{Brep, EdgeId, FaceId},
};

/// [`crate::blend::chamfer`], under `ctx`.
pub fn chamfer(
    ctx: &Ctx,
    body: &Brep,
    pairs: &[(&str, &str)],
    distance: f64,
    feature: &str,
) -> Result<Brep> {
    chamfer_named(ctx, body, &super::by_surface(pairs), distance, feature)
}

/// [`crate::blend::chamfer_named`], under `ctx`.
pub fn chamfer_named(
    ctx: &Ctx,
    body: &Brep,
    pairs: &[EdgeName],
    distance: f64,
    feature: &str,
) -> Result<Brep> {
    chamfer_with(
        ctx,
        body,
        Edges::Names(pairs),
        ChamferSize::Distance(distance),
        &ChamferOptions::default(),
        feature,
    )
}

/// [`crate::blend::chamfer_two_named`], under `ctx`.
pub fn chamfer_two_named(
    ctx: &Ctx,
    body: &Brep,
    pairs: &[EdgeName],
    along_a: f64,
    along_b: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::chamfer_two_named_in(
        &inner,
        body,
        super::Pairs(pairs, super::CHAIN_ANGLE, Rims::RIDE, Corner::Either),
        along_a,
        along_b,
        feature,
    ))
}

/// [`crate::blend::fillet`], under `ctx`.
pub fn fillet(
    ctx: &Ctx,
    body: &Brep,
    pairs: &[(&str, &str)],
    radius: f64,
    feature: &str,
) -> Result<Brep> {
    fillet_named(ctx, body, &super::by_surface(pairs), radius, feature)
}

/// [`crate::blend::fillet_edges`], under `ctx`.
pub fn fillet_edges(
    ctx: &Ctx,
    body: &Brep,
    edges: &[EdgeId],
    radius: f64,
    feature: &str,
) -> Result<Brep> {
    fillet_with(
        ctx,
        body,
        Edges::Ids(edges),
        Radius::Constant(radius),
        &FilletOptions::default(),
        feature,
    )
}

/// [`crate::blend::chamfer_edges`], under `ctx`.
pub fn chamfer_edges(
    ctx: &Ctx,
    body: &Brep,
    edges: &[EdgeId],
    distance: f64,
    feature: &str,
) -> Result<Brep> {
    chamfer_with(
        ctx,
        body,
        Edges::Ids(edges),
        ChamferSize::Distance(distance),
        &ChamferOptions::default(),
        feature,
    )
}

/// [`crate::blend::chamfer_two_edges`], under `ctx`.
pub fn chamfer_two_edges(
    ctx: &Ctx,
    body: &Brep,
    edge: EdgeId,
    first: FaceId,
    along_first: f64,
    along_other: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    let size = super::ChamferSize::Two(along_first, along_other);
    ctx.finish(super::chamfer_edge_in(
        &inner, body, edge, first, size, feature,
    ))
}

/// [`crate::blend::chamfer_distance_angle`], under `ctx`.
pub fn chamfer_distance_angle(
    ctx: &Ctx,
    body: &Brep,
    edge: EdgeId,
    first: FaceId,
    distance: f64,
    angle: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    let size = super::ChamferSize::DistanceAngle { distance, angle };
    ctx.finish(super::chamfer_edge_in(
        &inner, body, edge, first, size, feature,
    ))
}

/// [`crate::blend::fillet_named`], under `ctx`.
pub fn fillet_named(
    ctx: &Ctx,
    body: &Brep,
    pairs: &[EdgeName],
    radius: f64,
    feature: &str,
) -> Result<Brep> {
    fillet_with(
        ctx,
        body,
        Edges::Names(pairs),
        Radius::Constant(radius),
        &FilletOptions::default(),
        feature,
    )
}

/// [`crate::blend::fillet_conic`], under `ctx`.
pub fn fillet_conic(
    ctx: &Ctx,
    s: &Brep,
    edges: &[EdgeId],
    setback: f64,
    rho: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_conic_in(
        &inner,
        s,
        edges,
        setback,
        (rho, super::Measure::Straight),
        feature,
    ))
}

/// [`crate::blend::fillet_conic_two_edges`], under `ctx`.
#[allow(clippy::too_many_arguments)]
pub fn fillet_conic_two_edges(
    ctx: &Ctx,
    s: &Brep,
    edge: EdgeId,
    first: FaceId,
    along_first: f64,
    along_other: f64,
    rho: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_conic_two_edges_in(
        &inner,
        s,
        edge,
        first,
        along_first,
        along_other,
        rho,
        feature,
    ))
}

/// [`crate::blend::fillet_g2`], under `ctx`.
pub fn fillet_g2(
    ctx: &Ctx,
    s: &Brep,
    edges: &[EdgeId],
    offset: f64,
    center: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_g2_in(
        &inner, s, edges, offset, center, feature,
    ))
}

/// [`crate::blend::fillet_section`], under `ctx`.
pub fn fillet_section(
    ctx: &Ctx,
    s: &Brep,
    edges: &[EdgeId],
    setback: f64,
    ctrl: &[Vec2],
    weights: &[f64],
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_section_in(
        &inner, s, edges, setback, ctrl, weights, feature,
    ))
}

/// [`crate::blend::fillet_radii`], under `ctx`.
pub fn fillet_radii(ctx: &Ctx, s: &Brep, edges: &[(EdgeId, f64)], feature: &str) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_radii_in(
        &inner,
        s,
        edges,
        super::Fallback::Cut,
        feature,
    ))
}

/// [`crate::blend::chamfer_distances`], under `ctx`.
pub fn chamfer_distances(
    ctx: &Ctx,
    s: &Brep,
    edges: &[(EdgeId, f64)],
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::chamfer_distances_in(
        &inner, s, edges, feature,
    ))
}

/// [`crate::blend::fillet_setback`], under `ctx`.
pub fn fillet_setback(
    ctx: &Ctx,
    s: &Brep,
    edges: &[EdgeId],
    radius: f64,
    setback: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_setback_in(
        &inner,
        s,
        edges,
        radius,
        (setback, super::Fallback::Cut),
        feature,
    ))
}

/// [`crate::blend::fillet_setback_g2`], under `ctx`.
pub fn fillet_setback_g2(
    ctx: &Ctx,
    s: &Brep,
    edges: &[EdgeId],
    radius: f64,
    setback: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_setback_g2_in(
        &inner, s, edges, radius, setback, feature,
    ))
}

/// [`crate::blend::fillet_faces`], under `ctx`.
pub fn fillet_faces(
    ctx: &Ctx,
    s: &Brep,
    a: FaceId,
    b: FaceId,
    radius: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_faces_in(
        &inner, s, a, b, radius, feature,
    ))
}

/// [`crate::blend::full_round`], under `ctx`.
pub fn full_round(
    ctx: &Ctx,
    s: &Brep,
    side_a: FaceId,
    middle: FaceId,
    side_b: FaceId,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::full_round_in(
        &inner, s, side_a, middle, side_b, feature,
    ))
}

/// [`crate::blend::fillet_variable`], under `ctx`.
pub fn fillet_variable(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    r_from: f64,
    r_to: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_variable_in(
        &inner,
        s,
        e,
        from,
        r_from,
        r_to,
        (super::Law::Linear, super::Fallback::Cut),
        feature,
    ))
}

/// [`crate::blend::fillet_variable_section`], under `ctx`.
pub fn fillet_variable_section(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    r_from: f64,
    r_to: f64,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::fillet_variable_section_in(
        &inner, s, e, from, r_from, r_to, feature,
    ))
}

/// [`crate::blend::chamfer_variable`], under `ctx`.
#[allow(clippy::too_many_arguments)]
pub fn chamfer_variable(
    ctx: &Ctx,
    s: &Brep,
    e: EdgeId,
    from: Point3,
    first: FaceId,
    on_first: [f64; 2],
    on_other: [f64; 2],
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::shaped::chamfer_variable_in(
        &inner, s, e, from, first, on_first, on_other, feature,
    ))
}

/// [`crate::blend::fillet_with`], under `ctx`.
pub fn fillet_with(
    ctx: &Ctx,
    body: &Brep,
    edges: Edges,
    radius: Radius,
    options: &FilletOptions,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::options::fillet_in(
        &inner, body, edges, radius, options, feature,
    ))
}

/// [`crate::blend::chamfer_with`], under `ctx`.
pub fn chamfer_with(
    ctx: &Ctx,
    body: &Brep,
    edges: Edges,
    size: ChamferSize,
    options: &ChamferOptions,
    feature: &str,
) -> Result<Brep> {
    ctx.poll()?;
    ctx.enter(Stage::Blending, None);
    let inner = ctx.clone_without_progress();
    ctx.finish(super::options::chamfer_in(
        &inner, body, edges, size, options, feature,
    ))
}
