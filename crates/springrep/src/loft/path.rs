//! Lofts whose sides follow a path: each section read in the path's rotation-minimizing frame at
//! its place, matched and fitted across the sections there by arc length, and carried back out by
//! the frame at stations that double, as a path sweep's do, until every column follows its track.

use super::{
    Piece, Ring, Section, across, close, columns_of, match_holes, match_rings,
    rail::{Hom, Rail, hom, interpolation_pieces, point},
    ring, skin, smooth_band,
};
use crate::{
    Error, Result,
    error::invalid,
    geom::{Curve, plane_crossings},
    math::{Aabb, Frame, Vec3},
    profile::Profile,
    sweep::{Station, SweepOptions, column_at, stations},
    tol,
    topo::Brep,
};

pub(super) fn lofted(
    sections: &[Section],
    ruled: bool,
    path: &Curve,
    (u0, u1): (f64, f64),
    feature: &str,
) -> Result<Brep> {
    let n = sections.len();
    if n < 2 {
        return invalid("a loft along a path needs at least two sections");
    }
    if !(u0.is_finite() && u1.is_finite() && u1 > u0) {
        return invalid("a loft's path runs over an increasing range, first section to last");
    }
    if path.d1(u0).1.unit().is_none() {
        return invalid("a loft's path must start moving");
    }
    let eps = tol::ANGULAR * (u1 - u0);
    let everywhere = Aabb {
        min: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        max: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
    };
    let mut breaks = vec![u0];
    let mut at = vec![0];
    let mut from = u0;
    for (i, section) in sections.iter().enumerate().skip(1) {
        let to = if i == n - 1 {
            u1
        } else {
            let plane = (section.frame.origin, section.frame.z);
            let Some(u) = plane_crossings(path, (from, u1), plane, tol::LINEAR, &everywhere)
                .into_iter()
                .find(|&u| u > from + eps && u < u1 - eps)
            else {
                return invalid(
                    "a loft's path does not cross a section's plane after the one before",
                );
            };
            u
        };
        breaks.extend(
            path.breakpoints(from, to)
                .into_iter()
                .filter(|&b| b > from + eps && b < to - eps),
        );
        at.push(breaks.len());
        breaks.push(to);
        from = to;
    }
    let spans: Vec<_> = if ruled {
        (0..n - 1).map(|lo| (lo, lo + 1)).collect()
    } else {
        vec![(0, n - 1)]
    };
    let mut per = 8;
    'refine: loop {
        // Between each pair of breakpoints, every other station checks the fit.
        let mut us: Vec<f64> = breaks
            .windows(2)
            .flat_map(|b| {
                (0..2 * per).map(move |k| b[0] + (b[1] - b[0]) * k as f64 / (2 * per) as f64)
            })
            .collect();
        us.push(u1);
        let options = SweepOptions::default();
        let st = stations(path, &us, sections[0].frame.x, &options, 1.0)?;
        let indices: Vec<_> = at.iter().map(|&b| 2 * per * b).collect();
        let frames: Vec<Frame> = indices.iter().map(|&i| st[i].frame()).collect();
        if sections
            .iter()
            .zip(&frames)
            .any(|(s, f)| s.frame.z.dot(f.z).abs() <= tol::ANGULAR)
        {
            return invalid("a loft section's plane contains its path's direction there");
        }
        let local: Vec<Section> = sections
            .iter()
            .zip(&frames)
            .map(|(s, f)| {
                let to_local = f.to_transform().inverse();
                Section::new(s.profile.clone(), s.frame.transformed(&to_local))
            })
            .collect();
        let mut profiles: Vec<Profile> = sections
            .iter()
            .map(|s| s.profile.normalized_apart())
            .collect::<Result<_>>()?;
        if profiles
            .iter()
            .any(|p| p.loops.len() != profiles[0].loops.len())
        {
            return invalid("a loft's sections must all have as many holes");
        }
        match_holes(&local, &mut profiles);

        let mut b = Brep::new();
        let (mut faces, mut caps, mut first, mut last) = (Vec::new(), None, Vec::new(), Vec::new());
        for li in 0..profiles[0].loops.len() {
            let mut rings: Vec<Ring> = local
                .iter()
                .zip(&profiles)
                .map(|(s, p)| ring(s, &p.loops[li], Vec3::Z))
                .collect::<Result<_>>()?;
            match_rings(&mut rings)?;
            if rings.iter().all(|r| r.pieces.len() == 1) {
                let dir = rings[0].pieces[0].at(0.0) - rings[0].center;
                for r in &mut rings[1..] {
                    seat_seam(&mut r.pieces[0], dir);
                }
            }
            caps.get_or_insert([
                rings[0].frame.transformed(&frames[0].to_transform()),
                rings[n - 1]
                    .frame
                    .transformed(&frames[n - 1].to_transform()),
            ]);
            let mut pieces: Vec<Vec<Piece>> = rings.into_iter().map(|r| r.pieces).collect();
            let mut columns = columns_of(&pieces)?;
            let mut bands = Vec::new();
            for &(lo, hi) in &spans {
                let rows: Vec<_> = columns.iter().map(|col| col[lo..=hi].to_vec()).collect();
                // At the limit, as a path sweep's, a column within the tolerance will do.
                let limit = per * (breaks.len() - 1) >= 512;
                let near = tol::LINEAR / if limit { 1.0 } else { 10.0 };
                let Some(mut band) = fit(&rows, &indices[lo..=hi], &us, &st, per, near)? else {
                    if limit {
                        return Err(Error::Numerical(
                            "a loft misses its path at the fit limit".into(),
                        ));
                    }
                    per *= 2;
                    continue 'refine;
                };
                (band.lo, band.hi) = (lo, hi);
                bands.push(band);
            }
            for (i, f) in frames.iter().enumerate() {
                let to_world = f.to_transform();
                for piece in &mut pieces[i] {
                    piece.curve = piece.curve.transformed(&to_world);
                }
                for col in &mut columns {
                    for h in &mut col[i].pw {
                        *h = hom(f.to_world(point(*h)), h[3]);
                    }
                }
            }
            let names: Vec<_> = pieces[0].iter().map(|p| p.names.clone()).collect();
            let s = skin::add_sides(&mut b, &pieces, &columns, &bands, &names, feature)?;
            faces.extend(s.faces);
            first.push(s.first);
            last.push(s.last);
        }
        let caps =
            caps.ok_or_else(|| Error::InvalidInput("a loft section has no outline".into()))?;
        return close(b, faces, caps, &first, &last, feature);
    }
}

/// Starts a whole circle at its point in direction `dir` from its centre.
fn seat_seam(piece: &mut Piece, dir: Vec3) {
    let Curve::Circle(c) = &piece.curve else {
        return;
    };
    let start = dir.dot(c.frame.y).atan2(dir.dot(c.frame.x));
    let span = piece.t1 - piece.t0;
    (piece.t0, piece.t1) = (start, start + span);
}

/// One band whose columns stay within `near` of their tracks, or `None` if the stations must
/// double. The section fit runs by arc length, the cubic that follows its track in space by the
/// path's parameter.
fn fit(
    rows: &[Vec<Rail>],
    at: &[usize],
    us: &[f64],
    st: &[Station],
    per: usize,
    near: f64,
) -> Result<Option<skin::Band>> {
    let (a, z) = (at[0], at[at.len() - 1]);
    let (s0, s1) = (st[a].along, st[z].along);
    let fraction = |s: &Station| (s.along - s0) / (s1 - s0);
    let v = |u: f64| (u - us[a]) / (us[z] - us[a]);
    let params: Vec<_> = at.iter().map(|&i| fraction(&st[i])).collect();
    if !params.windows(2).all(|w| w[1] > w[0]) {
        return invalid("a loft's path has zero length between sections");
    }
    let acr = across(rows, &params)?;
    let vs: Vec<f64> = us[a..=z].iter().step_by(2).map(|&u| v(u)).collect();
    let world = interpolation_pieces(&vs, per)?;
    let mut tracks = Vec::with_capacity(rows.len());
    for col in rows {
        let ctrl: Vec<Vec<Hom>> = (0..col[0].pw.len())
            .map(|m| acr.apply(&col.iter().map(|r| r.pw[m]).collect::<Vec<_>>()))
            .collect();
        let track = |m: usize, s: &Station| {
            let h = acr.eval(&ctrl[m], fraction(s));
            hom(s.frame().to_world(point(h)), h[3])
        };
        let rails: Vec<Rail> = st[a..=z]
            .iter()
            .step_by(2)
            .map(|s| Rail {
                pw: (0..ctrl.len()).map(|m| track(m, s)).collect(),
                ..col[0].clone()
            })
            .collect();
        for m in 0..ctrl.len() {
            let fit = world.apply(&rails.iter().map(|r| r.pw[m]).collect::<Vec<_>>());
            for f in (a + 1..z).step_by(2) {
                let got = point(column_at(&world, &fit, v(us[f])));
                let d = got.dist(point(track(m, &st[f])));
                if !d.is_finite() || d > near {
                    return Ok(None);
                }
            }
        }
        tracks.push(rails);
    }
    smooth_band(&tracks, vs.len(), &world).map(Some)
}
