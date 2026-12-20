//! Where a plane cuts a solid: the cut's outline and its area.

use crate::{
    boolean,
    boolean::half_space,
    error::{Error, Result},
    geom::{Curve, Surface},
    math::{Point3, Vec3},
    measure, sheet, tol,
    topo::{Brep, FaceId},
};

/// Whether the plane face `f` of `b` lies in the plane through `origin` square to the unit `n`.
fn in_plane(b: &Brep, f: FaceId, origin: Point3, n: Vec3) -> bool {
    match &b.face(f).surface {
        Surface::Plane(pl) => {
            pl.frame.z.cross(n).norm() <= 1e-9
                && (pl.frame.origin - origin).dot(n).abs() <= 10.0 * tol::LINEAR
        }
        _ => false,
    }
}

/// The part of `s` on the unit normal's side of the plane, and its faces lying on the plane.
fn side(s: &Brep, origin: Point3, n: Vec3) -> Result<(Brep, Vec<FaceId>)> {
    let cut = boolean::intersection(s, &half_space(s, origin, n)?)?;
    let caps = cut
        .face_ids()
        .filter(|&f| in_plane(&cut, f, origin, n))
        .collect();
    Ok((cut, caps))
}

/// A solid and its faces lying on the plane, which together cover the part of the plane `s` holds:
/// the cut. Where the plane crosses `s` that is the cap of the part on the normal's side. Where it
/// lies along faces of `s`, the part on either side holds only some of it: below a ledge the cap
/// is the whole floor, above it only the step's foot, and at a box's top the part above is empty.
/// Then the cut is the union of the two sides' caps, each thickened away from the plane into a
/// slab on one side of it, and the faces of their union on the plane.
fn caps(s: &Brep, origin: Point3, normal: Vec3) -> Result<(Brep, Vec<FaceId>)> {
    if s.solid_ids().next().is_none() {
        return Ok((s.clone(), Vec::new()));
    }
    let n = normal
        .unit()
        .ok_or_else(|| Error::InvalidInput("a plane needs a normal".into()))?;
    let above = side(s, origin, n)?;
    if !s.face_ids().any(|f| in_plane(s, f, origin, n)) {
        return Ok(above);
    }
    let below = side(s, origin, -n)?;
    if above.1.is_empty() {
        return Ok(below);
    }
    if below.1.is_empty() {
        return Ok(above);
    }
    // Both slabs lie below the plane: the caps above it face down the normal and are thickened to
    // their front, those below face up it and are thickened to their back.
    let depth = 0.1 * measure::loose_bbox(s).diagonal().max(1.0);
    let slab = |(cut, caps): &(Brep, Vec<FaceId>), front: bool| -> Result<Brep> {
        let sheet = sheet::from_faces(cut, caps)?;
        let (f, b) = if front { (depth, 0.0) } else { (0.0, depth) };
        sheet::thicken(&sheet, f, b, sheet::Corners::Sharp, "section")
    };
    let held = boolean::union(&slab(&above, true)?, &slab(&below, false)?)?;
    let caps = held
        .face_ids()
        .filter(|&f| in_plane(&held, f, origin, n))
        .collect();
    Ok((held, caps))
}

/// Where the plane through `origin` square to `normal` cuts the boundary of `s`: each closed curve
/// as points along it, every chord within `tolerance` of the curve.
pub fn section(s: &Brep, origin: Point3, normal: Vec3, tolerance: f64) -> Result<Vec<Vec<Point3>>> {
    let (cut, caps) = caps(s, origin, normal)?;
    let mut out = Vec::new();
    for f in caps {
        for &l in &cut.face(f).loops {
            let mut pts: Vec<Point3> = Vec::new();
            for &c in &cut.lp(l).coedges {
                let co = cut.coedge(c);
                let edge = cut.edge(co.edge);
                let Some(curve) = &edge.curve else { continue };
                let (t0, t1) = edge.range;
                let mut run = Vec::new();
                chords(curve, t0, t1, tolerance, 0, &mut run);
                run.push(curve.eval(t1));
                if co.reversed {
                    run.reverse();
                }
                // Each run's last point is the next one's first.
                run.pop();
                pts.extend(run);
            }
            if !pts.is_empty() {
                out.push(pts);
            }
        }
    }
    Ok(out)
}

/// The area of the cut the plane through `origin` square to `normal` makes in `s`.
pub fn section_area(s: &Brep, origin: Point3, normal: Vec3) -> Result<f64> {
    let (cut, caps) = caps(s, origin, normal)?;
    Ok(caps.iter().map(|&f| measure::face_area(&cut, f)).sum())
}

/// Points along `c` from `t0` toward `t1`, `t1` left out, every chord within `tolerance` of the
/// curve: halved until each chord's middle and quarter points lie that close to it.
fn chords(c: &Curve, t0: f64, t1: f64, tolerance: f64, depth: u32, out: &mut Vec<Point3>) {
    let (a, b) = (c.eval(t0), c.eval(t1));
    let off = |t: f64| {
        let p = c.eval(t);
        match (b - a).unit() {
            Some(u) => (p - a).cross(u).norm(),
            None => p.dist(a),
        }
    };
    let worst = [0.25, 0.5, 0.75]
        .iter()
        .map(|&f| off(t0 + (t1 - t0) * f))
        .fold(0.0, f64::max);
    if depth >= 4 && (worst <= 0.5 * tolerance || depth >= 24) {
        out.push(a);
        return;
    }
    let m = 0.5 * (t0 + t1);
    chords(c, t0, m, tolerance, depth + 1, out);
    chords(c, m, t1, tolerance, depth + 1, out);
}

/// One piece of a section's outline: the curve it runs along, the stretch of it, and whether the
/// outline runs it backwards.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SectionEdge {
    pub curve: Curve,
    pub range: (f64, f64),
    pub reversed: bool,
}

/// Where the plane through `origin` square to `normal` cuts the boundary of `s`, as curves: each
/// closed outline as the pieces it is made of, in order. A circle the plane cuts from a cylinder
/// is a circle here, with its centre and radius.
pub fn section_curves(s: &Brep, origin: Point3, normal: Vec3) -> Result<Vec<Vec<SectionEdge>>> {
    let (cut, caps) = caps(s, origin, normal)?;
    let mut out = Vec::new();
    for f in caps {
        for &l in &cut.face(f).loops {
            let mut outline = Vec::new();
            for &c in &cut.lp(l).coedges {
                let co = cut.coedge(c);
                let edge = cut.edge(co.edge);
                if let Some(curve) = &edge.curve {
                    outline.push(SectionEdge {
                        curve: curve.clone(),
                        range: edge.range,
                        reversed: co.reversed,
                    });
                }
            }
            if !outline.is_empty() {
                out.push(outline);
            }
        }
    }
    Ok(out)
}
