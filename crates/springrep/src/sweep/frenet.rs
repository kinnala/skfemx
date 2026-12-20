//! A zero of curvature can lie between stations, even two with the same binormal.
//! Bound the curvature on each Bézier span and halve only where the bound allows a zero.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::{
    Result,
    error::invalid,
    geom::{Curve, bernstein::Net},
    loft::rail::Rail,
    math::{Point3, Vec3},
    tol,
};

const FLAT: &str = "a Frenet sweep needs nonzero curvature along the whole path";

pub(super) fn frame(path: &Curve, u: f64, length: f64) -> Result<(Point3, Vec3, Vec3)> {
    match bend(path, u, length) {
        Some((p, t, n, _)) => Ok((p, t, n)),
        None => invalid(FLAT),
    }
}

pub(super) fn bend(path: &Curve, u: f64, length: f64) -> Option<(Point3, Vec3, Vec3, f64)> {
    let (p, d, dd) = path.d2(u);
    let cross = d.cross(dd);
    let speed3 = d.norm().powi(3);
    if cross.norm() * length > tol::ANGULAR * speed3
        && let (Some(t), Some(b)) = (d.unit(), cross.unit())
    {
        return Some((p, t, b.cross(t), speed3 / cross.norm()));
    }
    None
}

pub(super) fn check(path: &Curve, breaks: &[f64], length: f64) -> Result<()> {
    let (start, end) = (breaks[0], breaks[breaks.len() - 1]);
    match path {
        Curve::Circle(_) => return Ok(()),
        Curve::Ellipse(e) => {
            // Curvature is least at greatest speed, at an end or a minor axis vertex.
            let offset = if e.major >= e.minor { FRAC_PI_2 } else { 0.0 };
            let u = start + (offset - start).rem_euclid(PI);
            if u < end {
                frame(path, u, length)?;
            }
            return Ok(());
        }
        _ => {}
    }
    for span in breaks.windows(2) {
        let (a, b) = (span[0], span[1]);
        let shift = path
            .period()
            .map_or(0.0, |p| p * ((a.midpoint(b) - path.domain().0) / p).floor());
        let rail = Rail::of_curve(path, a - shift, b - shift)?;
        if flat(&rail, length) {
            return invalid(FLAT);
        }
    }
    Ok(())
}

// For r = X/w, put D = w X′ − w′ X. Then r′ = D/w² and κ = |D × D′| w² / |D|³.
fn flat(rail: &Rail, length: f64) -> bool {
    let coord = |i: usize| Net {
        rows: rail.pw.len(),
        cols: 1,
        c: rail.pw.iter().map(|p| p[i]).collect(),
    };
    let w = coord(3);
    let dw = w.derivative(true);
    let d = [0, 1, 2].map(|i| {
        let x = coord(i);
        w.times(&x.derivative(true)).minus(&dw.times(&x))
    });
    let dd = d.each_ref().map(|v| v.derivative(true));
    let n = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| d[i].times(&dd[j]).minus(&d[j].times(&dd[i])));
    // Leave a span unresolved within this budget to the station fit.
    search(n, d, w, length, 60, &mut (1 << 14))
}

fn search(n: [Net; 3], d: [Net; 3], w: Net, length: f64, depth: usize, work: &mut usize) -> bool {
    if *work == 0 {
        return false;
    }
    *work -= 1;
    let least = Vec3::from_array(n.each_ref().map(|v| {
        let (lo, hi) = v.range();
        lo.max(-hi).max(0.0)
    }));
    let most = Vec3::from_array(d.each_ref().map(|v| {
        let (lo, hi) = v.range();
        hi.max(-lo)
    }));
    if least.norm() * w.range().0.powi(2) * length > tol::ANGULAR * most.norm().powi(3) {
        return false;
    }
    // A steep inflection can fall between adjacent floating point parameters.
    if depth == 0 {
        return true;
    }
    let split = |v: [Net; 3]| {
        let [[a, x], [b, y], [c, z]] = v.map(|q| q.halves(true));
        [[a, b, c], [x, y, z]]
    };
    let [n0, n1] = split(n);
    let [d0, d1] = split(d);
    let [w0, w1] = w.halves(true);
    search(n0, d0, w0, length, depth - 1, work) || search(n1, d1, w1, length, depth - 1, work)
}
