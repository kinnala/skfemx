//! A sheet bounded by one loop of spans.

use crate::{
    Error, Result, check,
    edit::tweak::fit_offset_curve,
    error::invalid,
    geom::{Curve, Surface},
    loft::rail::{Rail, hom},
    math::Vec2,
    sew::{
        self, Piece, Span,
        face::{self, Side},
    },
    tol,
    topo::{Brep, FaceName},
};

/// A sheet of one face named `feature.filled` inside a closed loop of spans, facing the side
/// the loop runs counter-clockwise about. A flat loop gives a plane. Otherwise at least two
/// spans are needed. They bound a Coons patch, with point sides for two or three spans and
/// cuts between spans nearest the quarters of the loop for more than four. A rational span
/// keeps its curve on the edge and is fitted by a cubic on the patch, to a tenth of the
/// linear tolerance at each fitted piece's middle. Holes are unsupported.
pub fn fill(boundary: &[Span], feature: &str) -> Result<Brep> {
    let n = boundary.len();
    let Some(first) = boundary.first().map(Span::start) else {
        return invalid("a fill needs a loop");
    };
    for (i, s) in boundary.iter().enumerate() {
        let end = s.end();
        if i + 1 < n && end.dist(first) <= tol::LINEAR {
            return Err(Error::Unsupported("a fill with holes".into()));
        }
        let gap = end.dist(boundary[(i + 1) % n].start());
        if !gap.is_finite() || gap > tol::LINEAR {
            return invalid(format!(
                "a fill's loop is open by {gap:.1e} mm after its span {i}"
            ));
        }
    }

    let mut uv = Vec::with_capacity(n);
    let surface = match Piece::planar(vec![boundary.to_vec()], "filled") {
        Ok(piece) => piece.surface,
        Err(_) if n == 1 => return invalid("a non-planar fill needs at least two spans"),
        Err(_) => patch(boundary, &mut uv)?,
    };
    let mut b = Brep::new();
    let vertices: Vec<_> = boundary.iter().map(|s| b.add_vertex(s.start())).collect();
    let mut sides = Vec::with_capacity(n);
    for (i, s) in boundary.iter().enumerate() {
        let (mut a, mut z) = (vertices[i], vertices[(i + 1) % n]);
        let reversed = s.t0 > s.t1;
        if reversed {
            std::mem::swap(&mut a, &mut z);
        }
        let range = (s.t0.min(s.t1), s.t0.max(s.t1));
        let edge = b.add_edge(s.curve.clone(), range, a, z);
        let (start, end, pcurve) = if let Some(&(start, end)) = uv.get(i) {
            (start, end, Some(face::affine(start, end, s.t0, s.t1)))
        } else {
            (surface.project(s.start()), surface.project(s.end()), None)
        };
        sides.push(Side {
            edge,
            reversed,
            start,
            end,
            pcurve,
        });
    }
    let f = face::add(&mut b, &surface, false, [sides]);
    b.set_face_names(f, [FaceName::new(feature, "filled")].into());
    b.add_shell(vec![f]);
    let issues = check::check_sheet(&b);
    if !issues.is_empty() {
        return Err(Error::InvalidResult(
            issues.into_iter().map(|i| i.message).collect(),
        ));
    }
    Ok(b)
}

fn patch(spans: &[Span], uv: &mut Vec<(Vec2, Vec2)>) -> Result<Surface> {
    let mut lengths = vec![0.0];
    for s in spans {
        let length = s
            .samples(8)
            .windows(2)
            .map(|w| w[0].dist(w[1]))
            .sum::<f64>();
        lengths.push(lengths[lengths.len() - 1] + length.max(tol::LINEAR));
    }
    let n = spans.len();
    let cuts = match n {
        2 => [0, 1, 1, 2, 2],
        3 => [0, 1, 2, 3, 3],
        _ => {
            let mut cuts = [0, 1, 2, 3, n];
            for i in 1..4 {
                let target = lengths[n] * i as f64 / 4.0;
                let distance = |k: usize| (lengths[k] - target).abs();
                let mut cut = cuts[i - 1] + 1;
                while cut < n + i - 4 && distance(cut + 1) < distance(cut) {
                    cut += 1;
                }
                cuts[i] = cut;
            }
            cuts
        }
    };
    let corners = [
        Vec2::ZERO,
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
        Vec2::ZERO,
    ];
    let mut side = |k: usize| -> Result<Rail> {
        let (a, z) = (cuts[k], cuts[k + 1]);
        let p = spans[a % n].start();
        if a == z {
            return Ok(Rail {
                degree: 1,
                knots: vec![0.0, 0.0, 1.0, 1.0],
                pw: vec![hom(p, 1.0); 2],
            });
        }
        if z == a + 1 {
            uv.push((corners[k], corners[k + 1]));
            return polynomial(&spans[a]);
        }
        let rails = spans[a..z]
            .iter()
            .map(polynomial)
            .collect::<Result<Vec<_>>>()?;
        let degree = rails.iter().fold(1, |d, r| d.max(r.degree));
        let mut knots = vec![0.0; degree + 1];
        let mut pw = vec![hom(p, 1.0)];
        let at = |i: usize| (lengths[i] - lengths[a]) / (lengths[z] - lengths[a]);
        for (i, r) in (a..z).zip(rails) {
            let (lo, hi) = (at(i), at(i + 1));
            let point = |t| corners[k].lerp(corners[k + 1], t);
            uv.push((point(lo), point(hi)));
            // Join at a full knot, sharing the control point at the join.
            let r = r.elevated(degree);
            knots.extend(
                r.knots[degree + 1..r.knots.len() - 1]
                    .iter()
                    .map(|t| lo + (hi - lo) * t),
            );
            pw.extend_from_slice(&r.pw[1..]);
        }
        knots.push(1.0);
        Ok(Rail { degree, knots, pw })
    };
    let [bottom, right, top, left] = [side(0)?, side(1)?, side(2)?, side(3)?];
    let surface = sew::coons_patch([bottom, top.reversed()], [left.reversed(), right])?;
    Ok(Surface::Nurbs(Box::new(surface)))
}

fn polynomial(s: &Span) -> Result<Rail> {
    let rational = match &s.curve {
        Curve::Circle(_) | Curve::Ellipse(_) => true,
        Curve::Nurbs(c) => c.weights().is_some(),
        _ => false,
    };
    if !rational {
        return Rail::of_curve(&s.curve, s.t0, s.t1);
    }
    let (a, z) = (s.t0.min(s.t1), s.t0.max(s.t1));
    let fit = fit_offset_curve(
        &|t| s.curve.eval(t),
        (a, z),
        None,
        &s.curve.breakpoints(a, z),
    )?;
    Rail::of_curve(&Curve::BSpline(fit), s.t0, s.t1)
}
