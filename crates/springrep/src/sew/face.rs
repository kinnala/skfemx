//! A face from its edges and their tracks in the parameter plane.

use crate::{
    geom::{Curve, Surface},
    math::Vec2,
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, PCurve},
};

pub(crate) struct Side {
    pub edge: EdgeId,
    pub reversed: bool,
    pub start: Vec2,
    pub end: Vec2,
    pub pcurve: Option<PCurve>,
}

pub(crate) fn affine(start: Vec2, end: Vec2, t0: f64, t1: f64) -> PCurve {
    let dir = (end - start) / (t1 - t0);
    PCurve::Affine {
        origin: start - dir * t0,
        dir,
    }
}

pub(crate) fn add(
    b: &mut Brep,
    surface: &Surface,
    reversed: bool,
    loops: impl IntoIterator<Item = Vec<Side>>,
) -> FaceId {
    let face = b.add_face(surface.clone(), reversed, []);
    for mut sides in loops {
        let mut specs = Vec::with_capacity(sides.len());
        for k in 0..sides.len() {
            let next = sides[(k + 1) % sides.len()].start;
            let side = &mut sides[k];
            let (edge, reversed) = (side.edge, side.reversed);
            let (start, end) = (side.start, side.end);
            let e = b.edge(edge);
            let pcurve = match (side.pcurve.take(), surface, &e.curve) {
                (Some(pc), _, _) => pc,
                (_, Surface::Plane(_), Some(Curve::Line(_))) => {
                    let (a, z) = e.range;
                    let (t0, t1) = if reversed { (z, a) } else { (a, z) };
                    affine(start, end, t0, t1)
                }
                _ => PCurve::Projected { seed: start },
            };
            specs.push(CoedgeSpec {
                edge,
                reversed,
                pcurve,
            });
            if gap_is_pole(surface, end, next) {
                let v = if reversed { e.start } else { e.end };
                specs.push(CoedgeSpec {
                    edge: b.add_degenerate_edge(v, (0.0, 1.0)),
                    reversed: false,
                    pcurve: PCurve::Affine {
                        origin: end,
                        dir: next - end,
                    },
                });
            }
        }
        b.add_loop(face, specs);
    }
    face
}

/// Whether `uv` is on a pole of the surface: `(u free, v free)` where the whole line of that
/// parameter through `uv` is one point. The derivative is the filter, [`Surface::line_is_point`]
/// the test: along a line where the surface only stands still the derivative vanishes too, and
/// the line is a curve that the loop runs along as along any other.
pub(crate) fn pole_free(s: &Surface, uv: Vec2) -> (bool, bool) {
    let (_, su, sv) = s.d1(uv.x, uv.y);
    (
        su.norm() <= tol::LINEAR && s.line_is_point(uv, false),
        sv.norm() <= tol::LINEAR && s.line_is_point(uv, true),
    )
}

/// Whether the step from `a` to `b` is a pole's span: one point in space, apart in parameters.
pub(crate) fn gap_is_pole(s: &Surface, a: Vec2, b: Vec2) -> bool {
    let free = pole_free(s, a);
    if free == (false, false) {
        return false;
    }
    let (du, dv) = ((a.x - b.x).abs(), (a.y - b.y).abs());
    let (moved, held) = (1e-9, 1e-6);
    (free.0 && du > moved && dv <= held) || (free.1 && dv > moved && du <= held)
}
