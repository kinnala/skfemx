//! The walls of a sweep as a sheet.

use crate::{
    Error, Result, check,
    math::{Frame, Point3, Vec3},
    profile::NamedSegment,
    sweep,
    topo::{Brep, FaceId},
};

fn finish(mut b: Brep, faces: &[FaceId]) -> Result<Brep> {
    for shell in sweep::sheets(&b, faces) {
        b.add_shell(shell);
    }
    let issues = check::check_sheet(&b);
    if issues.is_empty() {
        Ok(b)
    } else {
        Err(Error::InvalidResult(
            issues.into_iter().map(|i| i.message).collect(),
        ))
    }
}

/// Sweeps `run` on `frame`'s xy plane by `distance` along its normal, without caps. The segments
/// join end to end and close if the last ends where the first starts. Each face takes its segment's
/// names and fronts along its tangent crossed with the frame normal, for either sign of `distance`.
pub fn extrude(run: &[NamedSegment], frame: &Frame, distance: f64, feature: &str) -> Result<Brep> {
    let mut b = Brep::new();
    let faces = sweep::extrude_run(&mut b, run, frame, distance, feature)?;
    finish(b, &faces)
}

/// Turns a run as in [`extrude`] by `angle` radians about the line through `origin` along `dir`,
/// carrying its front with it. The axis must lie in the sketch plane and neither cross the run
/// nor contain a segment. A partial turn splits a segment where it touches the axis, keeping its
/// names on each piece. On a full turn each curved face has its own seam.
pub fn revolve(
    run: &[NamedSegment],
    frame: &Frame,
    origin: Point3,
    dir: Vec3,
    angle: f64,
    feature: &str,
) -> Result<Brep> {
    let mut b = Brep::new();
    let faces = sweep::revolve_run(&mut b, run, frame, origin, dir, angle, feature)?;
    finish(b, &faces)
}
