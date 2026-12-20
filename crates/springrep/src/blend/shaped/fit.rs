//! Whether a section blend's setbacks keep to its faces: the part of each face the blend takes,
//! from the edge to the contact, must hold no other edge of that face, or the setback runs past
//! the face and what is left is not the blend asked for.

use crate::{
    error::{Error, Result},
    geom::Curve,
    math::{Point3, Vec2, Vec3},
    tol,
    topo::{Brep, Edge, EdgeId, FaceId},
};

/// Where a face's part of a section blend lies on it: the points `q` of the face with `λ(q)`
/// strictly between nought, at the edge, and `len`, at the contact. Any measure along the face
/// that rises steadily from the edge serves.
#[derive(Clone, Copy, Debug)]
pub(super) enum Band {
    /// `λ(q) = (q − o)·dir`: along a plane from a straight edge, or along the axis on a
    /// cylinder, cone or sphere about it, whose sections climb steadily.
    Linear { o: Point3, dir: Vec3, len: f64 },
    /// `λ(q) = sign·(r(q) − r0)`, `r(q)` the distance from the axis through `o` along the unit
    /// `axis`: on a plane square to it.
    Radial {
        o: Point3,
        axis: Vec3,
        r0: f64,
        sign: f64,
        len: f64,
    },
    /// `λ` the turn in the sense `sign` about `centre` from `from`, in the section through the
    /// axis at `o` along `axis`: on a torus about it, whose other edges must be circles about it.
    Turn {
        o: Point3,
        axis: Vec3,
        centre: Vec2,
        from: Vec2,
        sign: f64,
        len: f64,
    },
}

impl Band {
    fn len(&self) -> f64 {
        match *self {
            Band::Linear { len, .. } | Band::Radial { len, .. } | Band::Turn { len, .. } => len,
        }
    }
}

/// The point `q`'s distance from the axis through `o` along the unit `axis`, and its height along
/// it.
pub(super) fn meridian(o: Point3, axis: Vec3, q: Point3) -> Vec2 {
    let v = q - o;
    let h = v.dot(axis);
    Vec2::new((v - axis * h).norm(), h)
}

/// The faces either side of `e`, in the order its coedges come.
pub(super) fn faces_of(s: &Brep, e: EdgeId) -> Result<[FaceId; 2]> {
    let faces: Vec<FaceId> = s
        .coedge_ids()
        .filter(|&c| s.coedge(c).edge == e)
        .map(|c| s.coedge_face(c))
        .collect();
    match faces[..] {
        [f, g] => Ok([f, g]),
        _ => Err(Error::InvalidInput(
            "a blended edge lies between two faces".into(),
        )),
    }
}

/// The parameters from `t0` to `t1`, in order, that part `curve` into pieces along each of which
/// its measure along `dir` runs one way: the ends, and where the curve is stationary along `dir`.
pub(super) fn breaks(curve: &Curve, dir: Vec3, t0: f64, t1: f64) -> Vec<f64> {
    let mut ts = vec![t0];
    ts.extend(curve.extremes(dir, t0, t1));
    ts.push(t1);
    ts.sort_by(f64::total_cmp);
    ts
}

/// The parameters from `t0` to `t1`, as ordered disjoint intervals, where `curve` lies on the
/// side of the plane through `o` that its unit normal `n` points away from, or on it. Between
/// [`breaks`] along `n` the distance from the plane runs one way, so a piece lies there whole, not
/// at all, or up to its one crossing, which halving finds to the last bit.
fn behind(curve: &Curve, t0: f64, t1: f64, o: Point3, n: Vec3) -> Vec<(f64, f64)> {
    let g = |t: f64| (curve.eval(t) - o).dot(n);
    let mut out: Vec<(f64, f64)> = Vec::new();
    for w in breaks(curve, n, t0, t1).windows(2) {
        let (a, b) = (w[0], w[1]);
        let (ga, gb) = (g(a), g(b));
        let piece = match (ga <= 0.0, gb <= 0.0) {
            (true, true) => (a, b),
            (false, false) => continue,
            (inside_a, _) => {
                // The crossing, between a parameter on each side.
                let (mut lo, mut hi) = if inside_a { (a, b) } else { (b, a) };
                loop {
                    let mid = 0.5 * (lo + hi);
                    if mid == lo || mid == hi {
                        break;
                    }
                    if g(mid) <= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                if inside_a { (a, lo) } else { (lo, b) }
            }
        };
        match out.last_mut() {
            Some(last) if last.1 >= piece.0 => last.1 = last.1.max(piece.1),
            _ => out.push(piece),
        }
    }
    out
}

/// Whether some point of `curve` from `t0` to `t1` lies in the convex region behind every one of
/// `sides`, each a point on a plane and its outward unit normal: where it lies behind each side is
/// found exactly ([`behind`]), whatever kind of curve it is, and those parts must share a point.
pub(super) fn meets(curve: &Curve, t0: f64, t1: f64, sides: &[(Point3, Vec3)]) -> bool {
    let mut parts = vec![(t0.min(t1), t0.max(t1))];
    for &(o, n) in sides {
        let mut kept = Vec::new();
        for &(a, b) in &parts {
            for (c, d) in behind(curve, a, b, o, n) {
                kept.push((c.max(a), d.min(b)));
            }
        }
        parts = kept;
        if parts.is_empty() {
            return false;
        }
    }
    true
}

/// The least and greatest `λ` of `band` over `curve` from `t0` to `t1`: at the ends and where the
/// curve is stationary along the measure.
fn band_range(t0: f64, t1: f64, curve: &Curve, band: &Band) -> Result<(f64, f64)> {
    let over = |dir: Vec3, lam: &dyn Fn(Point3) -> f64| {
        span(
            breaks(curve, dir, t0, t1)
                .iter()
                .map(|&t| lam(curve.eval(t))),
        )
    };
    let unplaced = || {
        Err(Error::Unsupported(
            "a section blend on a ring edge whose face has an edge it cannot place".into(),
        ))
    };
    match *band {
        Band::Linear { o, dir, .. } => Ok(over(dir, &|q| (q - o).dot(dir))),
        Band::Radial {
            o, axis, r0, sign, ..
        } => {
            let lam = |q: Point3| sign * (meridian(o, axis, q).x - r0);
            match curve {
                Curve::Line(l) => {
                    // Least where the line comes closest to the axis, greatest at an end.
                    let (a, b) = (curve.eval(t0), curve.eval(t1));
                    let d = l.dir - axis * l.dir.dot(axis);
                    let w = (a - o) - axis * (a - o).dot(axis);
                    let mut vals = vec![lam(a), lam(b)];
                    if d.dot(d) > 0.0 {
                        let t = (-w.dot(d) / d.dot(d)).clamp(0.0, (b - a).norm());
                        vals.push(lam(a + l.dir * t));
                    }
                    Ok(span(vals.into_iter()))
                }
                Curve::Circle(c) if c.frame.z.cross(axis).norm() <= tol::ANGULAR => {
                    // In a plane square to the axis a circle's distance from the axis's foot is
                    // stationary on the line through the foot and its centre.
                    let foot = o + axis * (c.frame.origin - o).dot(axis);
                    let towards = c.frame.origin - foot;
                    if towards.norm() <= tol::LINEAR {
                        let r = lam(curve.eval(t0));
                        return Ok((r, r));
                    }
                    Ok(over(towards, &lam))
                }
                _ => unplaced(),
            }
        }
        Band::Turn {
            o,
            axis,
            centre,
            from,
            sign,
            ..
        } => match curve {
            Curve::Circle(c)
                if c.frame.z.cross(axis).norm() <= tol::ANGULAR
                    && (c.frame.origin - o).cross(axis).norm() <= tol::LINEAR =>
            {
                let (f, q) = (from - centre, meridian(o, axis, curve.eval(t0)) - centre);
                let lam = sign * f.cross(q).atan2(f.dot(q));
                Ok((lam, lam))
            }
            _ => unplaced(),
        },
    }
}

/// The least and greatest of `vals`.
fn span(vals: impl Iterator<Item = f64>) -> (f64, f64) {
    vals.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    })
}

/// The part of the edge `x` on `curve` on the inner side of every plane `ends` (a point and the
/// normal toward that side): a line's parameters clipped to them exactly, another curve's whole
/// range unless it lies wholly outside one of them. `None` where nothing of it is inside.
fn within(x: &Edge, curve: &Curve, ends: &[(Point3, Vec3)]) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (x.range.0.min(x.range.1), x.range.0.max(x.range.1));
    for &(p, n) in ends {
        if let Curve::Line(l) = curve {
            // `(origin + t·dir − p)·n`, linear in `t`.
            let (at, rate) = ((l.origin - p).dot(n), l.dir.dot(n));
            if rate.abs() <= tol::ANGULAR {
                if at <= tol::LINEAR {
                    return None;
                }
                continue;
            }
            let cross = (tol::LINEAR - at) / rate;
            if rate > 0.0 {
                t0 = t0.max(cross);
            } else {
                t1 = t1.min(cross);
            }
            if t1 <= t0 {
                return None;
            }
        } else {
            let most = breaks(curve, n, t0, t1)
                .iter()
                .map(|&t| (curve.eval(t) - p).dot(n))
                .fold(f64::NEG_INFINITY, f64::max);
            if most <= tol::LINEAR {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Refuses a section blend of `e` whose part on face `faces[k]`, `bands[k]`, holds another edge
/// of that face between the planes `planes` the blend ends on (each a point and the normal toward
/// the edge). The edge's run is the blend's own, edges at the run's ends are where the blend runs
/// out, and a seam bounds nothing. On
/// a line the part between the planes is exact; a curve that crosses one is taken whole.
pub(super) fn fits(
    s: &Brep,
    run: &super::ends::Run,
    faces: [FaceId; 2],
    bands: &[Band; 2],
    planes: &[(Point3, Vec3)],
) -> Result<()> {
    let ends = &run.stops;
    for (f, band) in faces.into_iter().zip(bands) {
        for &lp in &s.face(f).loops {
            let coedges = &s.lp(lp).coedges;
            for &c in coedges {
                let id = s.coedge(c).edge;
                let x = s.edge(id);
                let seam = coedges.iter().filter(|&&o| s.coedge(o).edge == id).count() > 1;
                if run.edges.contains(&id)
                    || seam
                    || ends.contains(&x.start)
                    || ends.contains(&x.end)
                {
                    continue;
                }
                let Some(curve) = &x.curve else {
                    continue;
                };
                let Some((t0, t1)) = within(x, curve, planes) else {
                    continue;
                };
                let (lo, hi) = band_range(t0, t1, curve, band)?;
                if hi > tol::LINEAR && lo < band.len() - tol::LINEAR {
                    return Err(Error::InvalidInput(
                        "a section blend's setback runs past its face".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}
