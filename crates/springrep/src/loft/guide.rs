//! Lofts along guide curves. The side between two side edges is the Gordon surface of its curve
//! network (Gordon 1969): the two side edges one way, the section edges between them the other.
//! With `P_u` the ruled surface between the side edges, `P_v` the section edges interpolated
//! across the sections, and `P_uv` the same interpolation of the corners ruled across, the side
//! is `P_u + P_v − P_uv`, which runs along every curve of the network (Piegl and Tiller 1997,
//! §10.5). Where neither side edge has a guide, `P_u = P_uv` and the side is the skin.
//!
//! The sum is taken on the control points once the three surfaces share degrees and knots, so the
//! curves must be polynomial: a weight would make the sum of the points differ from the point of
//! the summed net. The guides are first reparameterized piecewise linearly, so each crosses every
//! section at one common parameter.

use super::{
    LoftOptions, Ring, Section,
    rail::{self, Across, Hom, Rail},
    skin::Band,
};
use crate::{
    Error, Result,
    error::invalid,
    geom::{Curve, Surface},
    math::{Point3, Vec3},
    tol,
    topo::Brep,
};

/// A guide curve over `range` of its parameter, from the first section to the last (or the apex).
#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    pub curve: Curve,
    pub range: (f64, f64),
}

/// Samples along a guide where it is tested for crossing a section's plane.
const SAMPLES: usize = 512;

fn rational(r: &Rail) -> bool {
    r.pw.iter().any(|h| (h[3] - 1.0).abs() > 1e-15)
}

/// The parameter where `g` crosses section `s`'s plane, strictly between its ends.
fn crossing(g: &Rail, s: &Section) -> Result<f64> {
    let f = |t: f64| (g.at(t) - s.frame.origin).dot(s.frame.z);
    let mut found = Vec::new();
    let mut prev = f(0.0);
    for i in 1..=SAMPLES {
        let t = i as f64 / SAMPLES as f64;
        let cur = f(t);
        if (prev < 0.0) != (cur < 0.0) {
            let (mut lo, mut hi) = ((i - 1) as f64 / SAMPLES as f64, t);
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                if (f(mid) < 0.0) == (prev < 0.0) {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            found.push(0.5 * (lo + hi));
        }
        prev = cur;
    }
    match found[..] {
        [t] if t > 0.0 && t < 1.0 => {
            // Bisection can land a rounding step off an existing knot. Use that
            // knot before reparameterizing: inserting another full break and
            // then merging the two in make_compatible leaves an extra pole.
            let knot = g
                .breaks()
                .into_iter()
                .find(|&k| (k - t).abs() <= rail::KNOT_TOL && g.at(k).dist(g.at(t)) <= tol::LINEAR);
            Ok(knot.unwrap_or(t))
        }
        _ => invalid("a loft's guide must cross each section between its ends once"),
    }
}

/// `data` at every row carried across the rows by `acr`: one rail in `v`.
fn across_rail(acr: &Across, data: &[Hom]) -> Rail {
    Rail {
        degree: acr.degree,
        knots: acr.knots.clone(),
        pw: acr.apply(data),
    }
}

/// A rail in `u` through `pw`, of `degree` on `knots`.
fn u_rail(degree: usize, knots: &[f64], pw: Vec<Hom>) -> Rail {
    Rail {
        degree,
        knots: knots.to_vec(),
        pw,
    }
}

/// The Gordon surface of one side: `col` the section rails at every row (compatible), `left` and
/// `right` its side edges at the same row parameters.
fn gordon(col: &[Rail], left: &Rail, right: &Rail, acr: &Across) -> Result<Surface> {
    let nu = col[0].pw.len();
    let row_data = |i: usize| -> Vec<Hom> { col.iter().map(|r| r.pw[i]).collect() };
    // Every surface as rails in `v`, one per control point in `u`: `P_v`, then `P_uv`, then `P_u`.
    let mut vr: Vec<Rail> = (0..nu).map(|i| across_rail(acr, &row_data(i))).collect();
    vr.push(across_rail(acr, &row_data(0)));
    vr.push(across_rail(acr, &row_data(nu - 1)));
    vr.push(left.clone());
    vr.push(right.clone());
    rail::make_compatible(&mut vr);
    let (dv, kv) = (vr[0].degree, vr[0].knots.clone());
    let nv = vr[0].pw.len();
    let (du0, ku0) = (col[0].degree, col[0].knots.clone());
    let lin = [0.0, 0.0, 1.0, 1.0];
    let mut net: Vec<Vec<Hom>> = Vec::new();
    let mut ku = Vec::new();
    let mut du = 0;
    for m in 0..nv {
        let mut us = vec![
            u_rail(du0, &ku0, (0..nu).map(|i| vr[i].pw[m]).collect()),
            u_rail(1, &lin, vec![vr[nu].pw[m], vr[nu + 1].pw[m]]),
            u_rail(1, &lin, vec![vr[nu + 2].pw[m], vr[nu + 3].pw[m]]),
        ];
        rail::make_compatible(&mut us);
        let row: Vec<Hom> = (0..us[0].pw.len())
            .map(|i| {
                let (v, uv, u) = (us[0].pw[i], us[1].pw[i], us[2].pw[i]);
                [
                    v[0] + u[0] - uv[0],
                    v[1] + u[1] - uv[1],
                    v[2] + u[2] - uv[2],
                    1.0,
                ]
            })
            .collect();
        du = us[0].degree;
        ku = us[0].knots.clone();
        net.push(row);
    }
    super::extended_surface((du, dv), (&ku, &kv), &net)
}

/// Lofts through `sections` and on to `apex` if given. Each guide runs through one loop from
/// the first section to the last or the apex. A guide through the interior of an edge splits
/// it there. Each loop starts at its first guide, and each guide must have the same vertex
/// index on every section. Guided loops need equal edge counts after splitting and polynomial
/// edges and guides. Unguided loops and face names follow [`super::loft`].
pub fn loft_guided(
    sections: &[Section],
    guides: &[Guide],
    apex: Option<Point3>,
    feature: &str,
) -> Result<Brep> {
    let options = LoftOptions {
        guides: guides.to_vec(),
        ..LoftOptions::default()
    };
    super::loft_with(sections, apex, false, &options, feature)
}

pub(super) struct LoopGuide {
    rail: Rail,
    params: Vec<f64>,
}

/// Take this loop's guides and make each crossing a vertex before matching the sections.
pub(super) fn split(
    rings: &mut [Ring],
    sections: &[Section],
    apex: Option<Point3>,
    remaining: &mut Vec<&Guide>,
) -> Result<Vec<LoopGuide>> {
    let n = sections.len();
    let mut guides = Vec::new();
    let (first, rest) = rings.split_at_mut(1);
    for g in remaining.extract_if(.., |g| first[0].vertex_at(g.curve.eval(g.range.0))) {
        let rail = Rail::of_curve(&g.curve, g.range.0, g.range.1)?;
        let mut params = vec![0.0];
        for (s, ring) in (1..n).zip(rest.iter_mut()) {
            let t = if s == n - 1 && apex.is_none() {
                1.0
            } else {
                crossing(&rail, &sections[s])?
            };
            if !ring.vertex_at(rail.at(t)) {
                return invalid("a loft's guide must run through one loop of every section");
            }
            params.push(t);
        }
        if let Some(a) = apex {
            if rail.end().dist(a) > tol::LINEAR {
                return invalid("a loft's guide must end at its apex");
            }
            params.push(1.0);
        }
        if params.windows(2).any(|w| w[1] <= w[0]) {
            return invalid("a loft's guides must reach its sections in order");
        }
        guides.push(LoopGuide { rail, params });
    }
    Ok(guides)
}

pub(super) fn align(rings: &mut [Ring], first: &LoopGuide) -> Result<()> {
    let k = rings[0].pieces.len();
    for (r, &t) in rings.iter_mut().zip(&first.params) {
        if r.pieces.len() != k {
            return Err(Error::Unsupported(
                "a guided loft between sections with different edge counts".into(),
            ));
        }
        let Some(start) = r.vertex_index(first.rail.at(t)) else {
            return invalid("a loft's guide misses a section");
        };
        r.pieces.rotate_left(start);
    }
    Ok(())
}

pub(super) fn band(
    columns: &[Vec<Rail>],
    guides: &[LoopGuide],
    ends: Option<[Option<Vec3>; 2]>,
    spacing: Option<&[f64]>,
) -> Result<Band> {
    if guides.iter().any(|g| rational(&g.rail)) || columns.iter().flatten().any(rational) {
        return Err(Error::Unsupported(
            "a loft along guides through rational curves".into(),
        ));
    }
    let rows = columns[0].len();
    let k = columns.len();
    let mean: Vec<f64> = (0..rows)
        .map(|s| guides.iter().map(|g| g.params[s]).sum::<f64>() / guides.len() as f64)
        .collect();
    let common = spacing.unwrap_or(&mean);
    let acr = if let Some(given) = ends {
        rail::clamped(common, given)?
    } else {
        rail::interpolation(common)?
    };
    let mut sides = vec![None; k];
    for LoopGuide { rail, params } in guides {
        let Some(j) = columns
            .iter()
            .position(|c| c[0].start().dist(rail.start()) <= tol::LINEAR)
        else {
            return invalid("a loft's guide misses its first section");
        };
        if sides[j].is_some()
            || columns[j]
                .iter()
                .zip(params)
                .any(|(r, &t)| r.start().dist(rail.at(t)) > tol::LINEAR)
        {
            return invalid("a loft's guides must run through distinct vertices in order");
        }
        let pw = &rail.pw;
        let tangents = [
            rail::point(pw[1]) - rail.start(),
            rail.end() - rail::point(pw[pw.len() - 2]),
        ];
        for (t, normal) in tangents.into_iter().zip(ends.unwrap_or_default()) {
            if let Some(d) = normal
                && t.unit_or_zero().dist(d.unit_or_zero()) > tol::ANGULAR
            {
                return invalid("a loft's guide disagrees with a normal end");
            }
        }
        sides[j] = Some(rail.reparameterized(params, common));
    }
    let sides: Vec<_> = sides
        .into_iter()
        .zip(columns)
        .map(|(guide, col)| match guide {
            Some(rail) => rail,
            None => across_rail(&acr, &col.iter().map(|r| r.pw[0]).collect::<Vec<_>>()),
        })
        .collect();
    let surfaces = (0..k)
        .map(|j| gordon(&columns[j], &sides[j], &sides[(j + 1) % k], &acr).map(Some))
        .collect::<Result<_>>()?;
    Ok(Band {
        lo: 0,
        hi: rows - 1,
        sides,
        surfaces,
    })
}
