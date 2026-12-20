//! A face that spans more than one turn of its surface, cut for writing so that each piece lies
//! within one.
//!
//! STEP writes a surface that closes in a direction the kernel wraps (a closed NURBS surface) over
//! one turn of that direction, with ends there, and a face's pcurves and its seam on that turn. A
//! face that spans more than a turn fits no one turn. Such a face is a band round its surface cut
//! open along a seam that runs aslant, as the side of a tumbled torus is: the sweep's end caps
//! meet the side along curves that run round it at a slant, and the band between them is one face
//! whose seam is one of those curves. Written over a turn, a reader finds its edges past the
//! surface's ends, or on both sides of them, and meshes or measures the face wrongly; written over
//! more than a turn, the surface lies on itself, and a reader that finds a face's course by
//! projecting its edges finds each in two places. Cut along a parameter line of the closed
//! direction at a place where both pieces lie within one turn, the aslant seam becomes an edge
//! between the two pieces, and each is written over its own turn.

use std::sync::Arc;

use super::write::ended;
use crate::{
    check,
    geom::{Curve, NurbsSurface, Surface},
    math::Vec2,
    topo::{Brep, CoedgeId, EdgeId, FaceId, PCurve},
};

/// Points read along each coedge to find where the face's loop crosses a parameter line.
const SAMPLES: usize = 64;

/// Where a face is cut: along the parameter line where direction `dir` (0 for `u`, 1 for `v`)
/// is `at`, in the parameters the face's own pcurves have there, between two crossings of its
/// loop, each a coedge's edge at a parameter of it and the other direction's parameter there.
struct Cut {
    dir: usize,
    at: f64,
    crossings: [(EdgeId, f64, f64); 2],
}

/// `b` with each face that spans more than one turn of its surface along a direction its STEP form
/// has ends in cut in two along a parameter line of that direction, so that each piece lies within
/// one turn, and, for each face of the result, the face of `b` it is or is a piece of. `None` where
/// no face is cut, or where the cut solid does not check, when the faces are written as they are.
///
/// Only a face of one loop, without poles, on a NURBS surface that closes in that direction alone,
/// spanning less than two turns, whose loop the line crosses at two points inside two edges, is
/// cut.
pub(super) fn within_turns(b: &Brep) -> Option<(Brep, Vec<FaceId>)> {
    let cached = b
        .arena()
        .within_turns
        .get_or_init(|| within_turns_anew(b).map(Arc::new))
        .as_ref()?;
    let (mut pieces, origin) = (**cached).clone();
    for (g, &src) in pieces.face_ids().zip(&origin) {
        pieces.set_face_names(g, b.face(src).names.clone());
    }
    Some((pieces, origin))
}

fn within_turns_anew(b: &Brep) -> Option<(Brep, Vec<FaceId>)> {
    let mut out: Option<Brep> = None;
    let mut from: Vec<(FaceId, FaceId)> = Vec::new();
    for f in b.face_ids() {
        let now = out.as_ref().unwrap_or(b);
        let Some(cut) = cut_of(now, f) else { continue };
        let mut next = now.clone();
        if let Some(g) = apply(&mut next, f, &cut) {
            from.push((g, f));
            out = Some(next);
        }
    }
    let mut out = out?;
    if !check::check(&out).is_empty() {
        return None;
    }
    let origin = out
        .face_ids()
        .map(|g| {
            from.iter()
                .find(|&&(made, _)| made == g)
                .map_or(g, |&(_, f)| f)
        })
        .collect();
    // ArenaMemo is keyed by geometry and topology alone; callers apply `b`'s current face names.
    out.rename_faces(|_| std::iter::empty());
    Some((out, origin))
}

/// Whole turns of `period` nearest `d`.
fn whole(d: f64, period: f64) -> f64 {
    (d / period).round() * period
}

/// Where face `f` is cut, if it is one [`within_turns`] cuts.
fn cut_of(b: &Brep, f: FaceId) -> Option<Cut> {
    let face = b.face(f);
    let surface = &face.surface;
    let Surface::Nurbs(n) = surface else {
        return None;
    };
    let [lp] = face.loops[..] else { return None };
    let dom = ended(&face.surface);
    let (dir, (lo_d, hi_d)) = match dom {
        (Some(d), None) => (0, d),
        (None, Some(d)) => (1, d),
        _ => return None,
    };
    let period = hi_d - lo_d;
    // The loop's course, each coedge moved by whole turns to start where the one before ends.
    let mut track: Vec<(CoedgeId, Vec<f64>, Vec<Vec2>)> = Vec::new();
    let mut end: Option<Vec2> = None;
    for &c in &b.lp(lp).coedges {
        let co = b.coedge(c);
        let edge = b.edge(co.edge);
        if edge.is_degenerate() {
            return None;
        }
        let (t0, t1) = edge.range;
        let ts: Vec<f64> = (0..=SAMPLES)
            .map(|k| {
                let s = k as f64 / SAMPLES as f64;
                if co.reversed {
                    t1 + (t0 - t1) * s
                } else {
                    t0 + (t1 - t0) * s
                }
            })
            .collect();
        let mut uvs = b.coedge_uvs(c, &ts);
        if uvs.len() != ts.len() {
            return None;
        }
        let by = end.map_or(0.0, |e| whole(at(e, dir) - at(uvs[0], dir), period));
        for uv in &mut uvs {
            set(uv, dir, at(*uv, dir) + by);
        }
        end = Some(uvs[SAMPLES]);
        track.push((c, ts, uvs));
    }
    let first = track.first()?.2[0];
    if whole(at(end?, dir) - at(first, dir), period) != 0.0 {
        return None;
    }
    let along = || {
        track
            .iter()
            .flat_map(|(_, _, uvs)| uvs.iter().map(|&uv| at(uv, dir)))
    };
    let lo = along().fold(f64::INFINITY, f64::min);
    let hi = along().fold(f64::NEG_INFINITY, f64::max);
    let span = hi - lo;
    if span <= period * (1.0 + 1e-9) || span >= 2.0 * period {
        return None;
    }
    // A line where both pieces lie within a turn: between `hi − period` and `lo + period`, clear
    // of the loop's vertices; of nine such, the one along which the surface is most regular, so
    // that the cut runs clear of where it folds, where a reader finds an edge's course on it badly.
    let (a, z) = (hi - period, lo + period);
    let corners: Vec<f64> = track.iter().map(|(_, _, uvs)| at(uvs[0], dir)).collect();
    let clear = |c: f64| corners.iter().all(|&v| (v - c).abs() > 1e-3 * period);
    (1..10)
        .map(|k| a + (z - a) * k as f64 / 10.0)
        .filter(|&c| clear(c))
        .filter_map(|line| cut_along(b, f, &track, (dir, period), line))
        .map(|cut| (regularity(n, &cut), cut))
        .max_by(|x, y| x.0.total_cmp(&y.0))
        .map(|(_, cut)| cut)
}

/// The least, along `cut`'s line between its two crossings, of the square of the sine of the
/// angle between the surface's two rates: near nought where the line crosses a fold.
fn regularity(n: &NurbsSurface, cut: &Cut) -> f64 {
    let (w0, w1) = (cut.crossings[0].2, cut.crossings[1].2);
    (0..=32)
        .map(|k| {
            let w = w0 + (w1 - w0) * k as f64 / 32.0;
            let (u, v) = if cut.dir == 0 {
                (cut.at, w)
            } else {
                (w, cut.at)
            };
            let (_, su, sv) = n.d1(u, v);
            let m = su.cross(sv);
            m.dot(m) / (su.dot(su) * sv.dot(sv))
        })
        .fold(f64::INFINITY, f64::min)
}

/// Face `f` cut along the line where direction `dir` is `line` in the course `track` its loop
/// takes, if the line crosses the loop at two points inside two edges the face uses once each.
fn cut_along(
    b: &Brep,
    f: FaceId,
    track: &[(CoedgeId, Vec<f64>, Vec<Vec2>)],
    (dir, period): (usize, f64),
    line: f64,
) -> Option<Cut> {
    let surface = &b.face(f).surface;
    let mut crossings = Vec::new();
    for (c, ts, uvs) in track {
        let by = at(uvs[0], dir) - at(b.coedge_uvs(*c, &ts[..1])[0], dir);
        for k in 0..SAMPLES {
            let (s0, s1) = (at(uvs[k], dir) - line, at(uvs[k + 1], dir) - line);
            if s0 == 0.0 || s1 == 0.0 || (s0 < 0.0) == (s1 < 0.0) {
                continue;
            }
            // Bisect between the two readings for where the edge's own point, projected onto the
            // surface, crosses the line, so the cut, which lies on the surface exactly, ends
            // where the edge's curve does and not only within its pcurve's fit.
            let edge = b.edge(b.coedge(*c).edge);
            let curve = edge.curve.as_ref().expect("no poles in the loop");
            let foot = |t: f64| surface.project_near(curve.eval(t), b.coedge_uvs(*c, &[t])[0]);
            let side = |t: f64| at(foot(t), dir) + by - line;
            let (mut inside, mut past) = (ts[k], ts[k + 1]);
            let below = side(inside) < 0.0;
            for _ in 0..80 {
                let mid = 0.5 * (inside + past);
                if mid == inside || mid == past {
                    break;
                }
                if (side(mid) < 0.0) == below {
                    inside = mid;
                } else {
                    past = mid;
                }
            }
            let t = 0.5 * (inside + past);
            let other = at(foot(t), 1 - dir);
            crossings.push((b.coedge(*c).edge, t, other, line - by));
        }
    }
    let [one, two] = crossings[..] else {
        return None;
    };
    // On two edges, where the face's own pcurves read the line at one place, so that a line
    // between the two crossings joins each piece's loop end to end.
    if one.0 == two.0 || (one.3 - two.3).abs() > 1e-9 * period {
        return None;
    }
    // Inside each edge, clear of its ends, and on edges the face does not use twice.
    for &(e, t, _, _) in &[one, two] {
        let (t0, t1) = b.edge(e).range;
        let margin = 1e-6 * (t1 - t0);
        let twice = b
            .edge_uses(e)
            .iter()
            .filter(|&&c| b.coedge_face(c) == f)
            .count()
            > 1;
        if t <= t0 + margin || t >= t1 - margin || twice {
            return None;
        }
    }
    Some(Cut {
        dir,
        at: one.3,
        crossings: [(one.0, one.1, one.2), (two.0, two.1, two.2)],
    })
}

/// Face `f` of `b` cut as `cut` says; returns the new face, or `None` where it could not be.
fn apply(b: &mut Brep, f: FaceId, cut: &Cut) -> Option<FaceId> {
    let Surface::Nurbs(n) = b.face(f).surface.clone() else {
        return None;
    };
    let [(e1, t1, w1), (e2, t2, w2)] = cut.crossings;
    let (m1, _) = b.split_edge(e1, t1);
    let (m2, _) = b.split_edge(e2, t2);
    let ((a, wa), (z, wz)) = if w1 < w2 {
        ((m1, w1), (m2, w2))
    } else {
        ((m2, w2), (m1, w1))
    };
    // The surface along the other direction at the line: exactly the surface there, in its own
    // parameter, so its pcurve on either piece is the line itself.
    let iso = n.iso_curve(cut.dir == 0, cut.at);
    let on = cut.at;
    let line = if cut.dir == 0 {
        PCurve::Affine {
            origin: Vec2::new(on, 0.0),
            dir: Vec2::new(0.0, 1.0),
        }
    } else {
        PCurve::Affine {
            origin: Vec2::new(0.0, on),
            dir: Vec2::new(1.0, 0.0),
        }
    };
    b.split_face(
        f,
        (a, z),
        (Curve::Nurbs(Box::new(iso)), (wa, wz)),
        (line.clone(), line),
    )
}

fn at(uv: Vec2, dir: usize) -> f64 {
    if dir == 0 { uv.x } else { uv.y }
}

fn set(uv: &mut Vec2, dir: usize, x: f64) {
    if dir == 0 {
        uv.x = x;
    } else {
        uv.y = x;
    }
}
