//! Joining cells across complete, opposing planar caps without intersecting their trim surfaces.

use super::{Piece, Span, sew_in};
use crate::{
    Result, boolean,
    ctx::Ctx,
    geom::{Curve, Surface},
    tol,
    topo::{Brep, FaceId},
};
use std::collections::BTreeSet;

/// Sew only cells linked by matching caps. Return the groups separately: partial contacts and
/// overlaps between them still need a Boolean. Within a group, sewing's self-intersection check
/// rejects cells that cross elsewhere. The signed volume cannot detect that overlap: the two
/// opposite caps cancel in the face integral whether or not the cells cross.
pub(crate) fn join_caps(cells: &[Brep]) -> Result<Option<Vec<Brep>>> {
    let mut removed = BTreeSet::new();
    let mut group: Vec<_> = (0..cells.len()).collect();
    for (i, a) in cells.iter().enumerate() {
        for f in a.face_ids() {
            if !matches!(a.face(f).surface, Surface::Plane(_)) {
                continue;
            }
            for (j, b) in cells[..i].iter().enumerate() {
                let Some(g) = b
                    .face_ids()
                    .find(|&g| !removed.contains(&(j, g)) && opposite(a, f, b, g))
                else {
                    continue;
                };
                removed.extend([(i, f), (j, g)]);
                let (old, new) = (group[i], group[j]);
                for id in &mut group {
                    if *id == old {
                        *id = new;
                    }
                }
                break;
            }
        }
    }
    if removed.is_empty() {
        return Ok(None);
    }
    let mut groups = vec![Vec::new(); cells.len()];
    for (i, id) in group.into_iter().enumerate() {
        groups[id].push(i);
    }
    let mut out = Vec::new();
    for ids in groups.into_iter().filter(|ids| !ids.is_empty()) {
        if let [i] = ids[..] {
            out.push(cells[i].clone());
            continue;
        }
        let mut pieces = Vec::new();
        let mut names = Vec::new();
        for i in ids {
            let cell = &cells[i];
            for f in cell.face_ids().filter(|&f| !removed.contains(&(i, f))) {
                let face = cell.face(f);
                let loops = face
                    .loops
                    .iter()
                    .map(|&lp| {
                        cell.lp(lp)
                            .coedges
                            .iter()
                            .filter_map(|&c| {
                                let co = cell.coedge(c);
                                let e = cell.edge(co.edge);
                                let (a, b) = e.range;
                                let (a, b) = if co.reversed { (b, a) } else { (a, b) };
                                Some(Span::new(e.curve.clone()?, a, b))
                            })
                            .collect()
                    })
                    .collect();
                pieces.push(Piece {
                    surface: face.surface.clone(),
                    loops,
                    name: "cell".into(),
                    reversed: Some(face.reversed),
                });
                names.push(&face.names);
            }
        }
        out.push(sew_in(&Ctx::NONE, &pieces, tol::LINEAR, |i| {
            names[i].clone()
        })?);
    }
    Ok(Some(out))
}

/// The same plane facing opposite ways and the same ring traversed in reverse, up to its start.
fn opposite(a: &Brep, f: FaceId, b: &Brep, g: FaceId) -> bool {
    let (u, v) = (a.face(f), b.face(g));
    let (Surface::Plane(p), Surface::Plane(q)) = (&u.surface, &v.surface) else {
        return false;
    };
    let ([l], [r]) = (&u.loops[..], &v.loops[..]) else {
        return false;
    };
    if (p.frame.z.dot(q.frame.z) > 0.0) == (u.reversed == v.reversed)
        || !boolean::same_domain(&u.surface, &v.surface)
    {
        return false;
    }
    let (x, y) = (&a.lp(*l).coedges, &b.lp(*r).coedges);
    x.len() == y.len()
        && (0..y.len()).any(|k| {
            x.iter()
                .zip(y.iter().rev().cycle().skip(k))
                .all(|(&i, &j)| {
                    let (ca, cb) = (a.coedge(i), b.coedge(j));
                    let (ea, eb) = (a.edge(ca.edge), b.edge(cb.edge));
                    let (Some(s), Some(t)) = (&ea.curve, &eb.curve) else {
                        return false;
                    };
                    let steps = match (s, t) {
                        (Curve::Line(_), Curve::Line(_)) => 1,
                        (
                            Curve::Circle(_) | Curve::Ellipse(_),
                            Curve::Circle(_) | Curve::Ellipse(_),
                        ) => 4,
                        _ => return false,
                    };
                    (0..=steps).all(|i| {
                        let at = |(lo, hi): (f64, f64), rev: bool| {
                            let step = if rev { steps - i } else { i };
                            lo + (hi - lo) * step as f64 / steps as f64
                        };
                        s.eval(at(ea.range, ca.reversed))
                            .dist(t.eval(at(eb.range, !cb.reversed)))
                            <= tol::LINEAR
                    })
                })
        })
}
