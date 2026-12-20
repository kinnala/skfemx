//! The functions of [`crate::ctx::measure`] that poll as they go: the measures of a whole arena,
//! with a [`Ctx`] first. Each reports [`Stage::Measuring`](crate::ctx::Stage::Measuring), counting faces as they are integrated,
//! and polls before each face.

use super::{
    MassProperties, each_face_in, face_exact, face_moments, from_moments, moment_reference,
};
use crate::{
    Result,
    ctx::Ctx,
    topo::{Brep, FaceId},
};

/// [`crate::measure::area`], under `ctx`.
pub fn area(ctx: &Ctx, b: &Brep) -> Result<f64> {
    ctx.poll()?;
    let (c, scale) = moment_reference(b);
    let faces: Vec<FaceId> = b.face_ids().collect();
    let per = each_face_in(ctx, b, &faces, |f| face_exact(b, f, c, scale).0);
    ctx.finish(per.map(|per| per.into_iter().sum()))
}

/// [`crate::measure::volume`], under `ctx`.
pub fn volume(ctx: &Ctx, b: &Brep) -> Result<f64> {
    ctx.poll()?;
    let (c, scale) = moment_reference(b);
    let faces: Vec<FaceId> = b.solid_ids().flat_map(|s| b.solid_faces(s)).collect();
    let per = each_face_in(ctx, b, &faces, |f| face_exact(b, f, c, scale).1);
    ctx.finish(per.map(|per| per.into_iter().sum()))
}

/// [`crate::measure::area_and_volume`], under `ctx`.
pub fn area_and_volume(ctx: &Ctx, b: &Brep) -> Result<(f64, f64)> {
    ctx.poll()?;
    let (c, scale) = moment_reference(b);
    let faces: Vec<FaceId> = b.face_ids().collect();
    let per = each_face_in(ctx, b, &faces, |f| face_exact(b, f, c, scale));
    ctx.finish(per.map(|per| {
        let area = per.iter().map(|x| x.0).sum();
        let volume = b
            .solid_ids()
            .map(|s| {
                b.solid_faces(s)
                    .into_iter()
                    .map(|f| per[f.index()].1)
                    .sum::<f64>()
            })
            .sum();
        (area, volume)
    }))
}

/// [`crate::measure::mass_properties`], under `ctx`.
pub fn mass_properties(ctx: &Ctx, b: &Brep) -> Result<MassProperties> {
    ctx.poll()?;
    let (c, scale) = moment_reference(b);
    let faces: Vec<FaceId> = b.solid_ids().flat_map(|s| b.solid_faces(s)).collect();
    let per = each_face_in(ctx, b, &faces, |f| face_moments(b, f, c, scale));
    ctx.finish(per.map(|per| {
        let mut m = [0.0; 10];
        for fm in per {
            for i in 0..10 {
                m[i] += fm[i];
            }
        }
        from_moments(m, c)
    }))
}
