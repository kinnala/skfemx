//! A moving sweep's faces cut where they pass through one another, from seeds solved on the
//! surfaces (doc/design.md, "Sweeps of solids"): where a piece of one face's boundary crosses
//! another face, exactly, by the curve's meeting with the surface; from each such point the curve
//! where the two faces cross, traced on both surfaces; where that curve crosses a third face,
//! solved on all three. Each face is split along its crossing curves and keeps the regions the
//! moving body does not reach into (Ilieş and Shapiro 1999), and the pieces are sewn once.
//!
//! The contacts the sweep makes by construction, where a sheet starts on the body's face along a
//! grazing curve or meets an end of the sweep, are the pieces the faces already share: they are
//! never found again by intersecting surfaces.

use std::collections::BTreeSet;
use std::rc::Rc;

use super::{Reach, Sub, cut_trim, pinch, still};
use crate::{
    Error, Result,
    boolean::{
        arrange, csi,
        domain::{Domain, Trim, UvMap, Where},
        fold, march, pierce,
        sew::{self, OutFace, PieceGeom},
    },
    ctx::Ctx,
    geom::{
        Bezier, Curve, Surface, UvPair, refine_across, refine_across_near, refine_on_contour,
        refine_onto_both_near, roots_across, roots_across_near,
    },
    hash::HashMap,
    math::{Aabb, Point3, Vec2, Vec3},
    sweep::solid::grazing::FIT,
    tol,
    topo::pcurve::fit_spline,
};

/// A search for where a piece passes through a face on a spline surface: the piece and the
/// face, the piece's curve over the stretches the body is not proved to bury, and the surface
/// over the face's parameters.
struct Search<'a> {
    at: (usize, usize),
    curve: &'a Curve,
    ranges: &'a [(f64, f64)],
    surface: &'a crate::geom::NurbsSurface,
    lo: Vec2,
    hi: Vec2,
}

/// Where one stretch passes through third faces: its parameters with the vertices there, and
/// the vertices with the three faces that cross at each.
type Thirds = (Vec<(f64, usize)>, Vec<Triple>);

/// A search for where a stretch passes through a third face: the stretch and the face, the
/// stretch's curve and range, and the face's surface.
type Third<'a> = (usize, usize, &'a Curve, (f64, f64), &'a Surface);

/// A search for where an edge passes through a face on its own sheet's surface: the piece and
/// the face, the surface, the piece's curve, range and ends, its curve in the surface's
/// parameters where known with how far the piece's own may lie from it, and the discs about
/// the pinches it ends at.
struct Fold<'a> {
    k: usize,
    j: usize,
    surface: &'a crate::geom::NurbsSurface,
    curve: &'a Curve,
    range: (f64, f64),
    ends: [Point3; 2],
    image: Option<Image>,
    plane: Option<(Curve, (f64, f64))>,
    pad: f64,
    discs: Vec<pinch::Disc>,
}

/// Two pieces to search for where they meet: each one's index, curve and range.
type Pair<'a> = (usize, usize, &'a Curve, (f64, f64), &'a Curve, (f64, f64));

/// A vertex where three faces cross, with the three.
type Triple = (usize, [usize; 3]);

/// A piece's meetings with a surface: its parameter at each, with the surface's where known.
type Meetings = Vec<(f64, Option<Vec2>)>;

/// A vertex where a sheet passes through itself, with its parameters on the two sheets.
type SheetSeed = (usize, Vec2, Vec2);

/// A piece's curve in an edge's plane: the plane's piece, the curve, its range and its pad.
pub(crate) type ImageCurve = (usize, Rc<Curve>, (f64, f64), f64);

/// A stretch of the curve where two faces cross, between two vertices.
#[derive(Clone)]
struct Stretch {
    faces: (usize, usize),
    curve: Rc<Curve>,
    range: (f64, f64),
    ends: (usize, usize),
    /// The curve's points with their parameters on each face, as the walk along it solved them:
    /// on a spline surface that crosses itself a point of space has two, and only these say
    /// which sheet the curve runs on.
    sheets: Option<Rc<Vec<(Point3, Vec2, Vec2)>>>,
}

/// The solid `faces` bound once each is cut where the others pass through it and keeps what
/// `reach` does not reach into. `faces` lie on `pieces` between the vertices of `pool`, and
/// share every piece of their boundaries in pairs.
pub(in crate::sweep::solid) fn crossed(
    faces: Vec<OutFace>,
    mut pool: Vec<Point3>,
    mut pieces: Vec<PieceGeom>,
    pinches: &[usize],
    images: &Images,
    reach: &Reach,
) -> Result<Brep> {
    let doms: Vec<Domain> = faces
        .iter()
        .map(|f| Domain::new(f.surface.clone(), f.reversed, f.loops.clone()))
        .collect();
    let boxes: Vec<Aabb> = doms.iter().map(crate::boolean::face_bbox).collect();
    let mut owners: HashMap<usize, Vec<usize>> = HashMap::default();
    for (i, f) in faces.iter().enumerate() {
        for t in f.loops.iter().flatten() {
            owners.entry(t.piece).or_default().push(i);
        }
    }
    let used: BTreeSet<usize> = owners.keys().copied().collect();
    // The stretches of each piece the body is not proved to bury: only there can a face's edge
    // meet another face on the swept solid's boundary.
    let open: HashMap<usize, Vec<(f64, f64)>> = used
        .iter()
        .filter_map(|&k| {
            let c = pieces[k].curve.as_ref()?;
            Some((k, open_ranges(c, pieces[k].range, reach)))
        })
        .collect();
    let in_open = |k: usize, t: f64| open[&k].iter().any(|r| r.0 <= t && t <= r.1);
    // A box the body reaches the middle of deeper than its half width is buried throughout, the
    // depth changing no faster than the point moves: no part of a surface in it bounds anything.
    let buried = |bb: &Aabb| reach.deeper_than(bb.center(), 0.5 * bb.diagonal() + reach.hair);
    // Boxes that hold each piece's open stretches.
    let piece_boxes: HashMap<usize, Vec<Aabb>> = open
        .iter()
        .map(|(&k, ranges)| {
            let c = pieces[k].curve.as_ref();
            let boxes = ranges
                .iter()
                .filter_map(|&r| Some(padded(&crate::boolean::curve_bbox(c?, r), tol::LINEAR)))
                .collect();
            (k, boxes)
        })
        .collect();
    // A spline surface that passes near itself has sheets the nearest point along an edge does
    // not follow: the edge's roots on every sheet, each proved.
    let mut jobs: Vec<Search> = Vec::new();
    let mut lying: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &k in &used {
        let pg = &pieces[k];
        let Some(curve) = pg.curve.as_deref() else {
            continue;
        };
        let bb = crate::boolean::curve_bbox(curve, pg.range);
        for j in 0..faces.len() {
            let Surface::Nurbs(n) = &faces[j].surface else {
                continue;
            };
            let other = |i: usize| faces[i].surface != faces[j].surface;
            let (a, b) = (pg.range.0.min(pg.range.1), pg.range.0.max(pg.range.1));
            let along_side = faces[j].loops.iter().flatten().any(|t| {
                let (lo, hi) = (t.t0.min(t.t1), t.t0.max(t.t1));
                t.curve.as_ref().is_some_and(|c| **c == *curve) && (b <= lo || hi <= a)
            });
            if owners[&k].contains(&j)
                || owners[&k].iter().any(|&i| !other(i))
                || !overlap(&bb, &boxes[j])
                || along_side
            {
                continue;
            }
            // An edge that lies along the surface, where the search for roots settles nothing,
            // meets the face where it crosses the face's boundary (below).
            if pierce::along(curve, pg.range, n) {
                lying.insert((k, j));
                continue;
            }
            jobs.push(Search {
                at: (k, j),
                curve,
                ranges: &open[&k],
                surface: n,
                lo: doms[j].lo,
                hi: doms[j].hi,
            });
        }
    }
    let mut searched: HashMap<(usize, usize), Option<Meetings>> = HashMap::default();
    {
        for job in &jobs {
            let over = |b: &Bezier| {
                b.lo.x <= job.hi.x
                    && job.lo.x <= b.hi.x
                    && b.lo.y <= job.hi.y
                    && job.lo.y <= b.hi.y
                    && !buried(&b.bbox())
            };
            let mut all = Some(Vec::new());
            for &r in job.ranges {
                match (pierce::roots_in(job.curve, r, job.surface, &over), &mut all) {
                    (Some(hits), Some(list)) => {
                        list.extend(hits.into_iter().map(|x| (x.t, Some(x.uv))))
                    }
                    _ => all = None,
                }
            }
            searched.insert(job.at, all);
        }
    }
    // Step 1: where each boundary piece passes through a face it does not bound.
    let mut cuts: HashMap<usize, Vec<f64>> = HashMap::default();
    let mut seeds: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    let mut contacts: Vec<Contact> = Vec::new();
    for &k in &used {
        let pg = pieces[k].clone();
        let Some(curve) = pg.curve.clone() else {
            continue;
        };
        let bb = crate::boolean::curve_bbox(&curve, pg.range);
        for j in 0..faces.len() {
            // Faces on one surface are regions of one sheet: they meet only where the sheet
            // crosses itself, which is not a meeting of two surfaces.
            let other = |i: usize| faces[i].surface != faces[j].surface;
            if owners[&k].contains(&j)
                || !owners[&k].iter().any(|&i| other(i))
                || !overlap(&bb, &boxes[j])
            {
                continue;
            }
            let s = &faces[j].surface;
            let dom = &doms[j];
            // The edge's meetings with the surface, each with its place on it where known.
            let mut found: Option<Vec<(f64, Option<Vec2>)>> = None;
            if matches!(s, Surface::Nurbs(_)) {
                // An edge of a face on this spline surface lies in it: it passes through the
                // face only on another sheet, where the surface crosses itself (below).
                if owners[&k].iter().any(|&i| !other(i)) {
                    continue;
                }
                // A piece on the curve one of the face's own edges runs along, beyond that
                // edge, lies along the surface's side there, not across it: the two meet at
                // the vertex between them, which both hold.
                let along_side = faces[j].loops.iter().flatten().any(|t| {
                    let (lo, hi) = (t.t0.min(t.t1), t.t0.max(t.t1));
                    let (a, b) = (pg.range.0.min(pg.range.1), pg.range.0.max(pg.range.1));
                    t.curve.as_ref().is_some_and(|c| **c == *curve) && (b <= lo || hi <= a)
                });
                if along_side {
                    continue;
                }
                found = searched.remove(&(k, j)).flatten();
            }
            let found = match found {
                Some(found) => found,
                None => {
                    // An edge lying in the surface meets the face where it crosses the face's
                    // boundary.
                    let hits =
                        (!lying.contains(&(k, j))).then(|| csi::curve_surface(&curve, pg.range, s));
                    let ts = if hits.as_ref().is_none_or(|h| h.on_surface) {
                        let (inside, at) = in_surface(&curve, pg.range, dom);
                        if inside {
                            return Err(Error::Unsupported(
                                "a swept face's edge runs inside another swept face".into(),
                            ));
                        }
                        at
                    } else {
                        hits.map(|h| h.ts).unwrap_or_default()
                    };
                    ts.into_iter().map(|t| (t, None)).collect()
                }
            };
            for (t, at) in found {
                if !in_open(k, t) {
                    continue;
                }
                let p = curve.eval(t);
                // On a surface that passes through itself the nearest point can lie on the other
                // sheet: the point is on the face where its own place is, or any of its feet.
                let on_face =
                    |uv: &Vec2| s.eval(uv.x, uv.y).dist(p) <= tol::LINEAR && dom.winding(*uv) != 0;
                let held = at.is_some_and(|uv| dom.winding(uv) != 0)
                    || !matches!(dom.locate(p), Where::Outside)
                    || s.project_all(p).iter().any(on_face);
                if !held {
                    continue;
                }
                let uv = at.unwrap_or_else(|| s.project(p));
                let sine = curve.d1(t).1.unit_or_zero().dot(s.normal(uv.x, uv.y)).abs();
                // The gap from the edge's point at `x` to the surface's sheet the meeting is on.
                let gap = |x: f64| {
                    let q = curve.eval(x);
                    let w = s.project_near(q, uv);
                    s.eval(w.x, w.y).dist(q)
                };
                // Where the edge meets the surface at a small angle, or only touches it, the
                // meeting is settled only to the band where the edge lies within the tolerance
                // of the surface: an end of the edge the edge reaches from the meeting without
                // leaving that band is the meeting.
                let end_at = |v: usize| if v == pg.v0 { pg.range.0 } else { pg.range.1 };
                let banded = |v: usize| {
                    let e = end_at(v);
                    (0..=4).all(|q| gap(t + (e - t) * q as f64 / 4.0) <= tol::LINEAR)
                };
                let mut ends = [pg.v0, pg.v1];
                ends.sort_by(|&x, &y| pool[x].dist(p).total_cmp(&pool[y].dist(p)));
                let at_end = ends
                    .into_iter()
                    .find(|&v| pool[v].dist(p) <= tol::LINEAR || banded(v));
                let v = match at_end {
                    Some(v) => v,
                    None => {
                        if sine <= tol::TANGENT {
                            return Err(Error::Unsupported(format!(
                                "a swept face's edge touches another swept face at ({:.6}, \
                                 {:.6}, {:.6}) without crossing it",
                                p.x, p.y, p.z
                            )));
                        }
                        cuts.entry(k).or_default().push(t);
                        vertex(&mut pool, p)
                    }
                };
                for &i in owners[&k].iter().filter(|&&i| other(i)) {
                    let key = (i.min(j), i.max(j));
                    let list = seeds.entry(key).or_default();
                    if !list.contains(&v) {
                        list.push(v);
                    }
                }
                // An edge that leaves its end in the face tangent to it lies in the face, as far
                // as the tolerance tells, out to where it parts from it: over more than the
                // resolved length that stretch of the edge is the face's cut, and the curve
                // where the faces cross starts where it ends.
                if at_end == Some(v)
                    && sine <= tol::TANGENT
                    && let Some((t1, feet)) = contact(&curve, (t, end_at(other_end(&pg, v))), s, uv)
                {
                    let w = vertex(&mut pool, curve.eval(t1));
                    if w != pg.v0 && w != pg.v1 {
                        cuts.entry(k).or_default().push(t1);
                        for &i in owners[&k].iter().filter(|&&i| other(i)) {
                            let list = seeds.entry((i.min(j), i.max(j))).or_default();
                            if !list.contains(&w) {
                                list.push(w);
                            }
                        }
                        contacts.push(Contact {
                            piece: k,
                            face: j,
                            ends: (v, w),
                            feet,
                        });
                    }
                }
            }
        }
    }
    // A face's own vertex lying on another face is where the two meet, whatever its pieces' roots
    // at their ends read.
    for (i, face) in faces.iter().enumerate() {
        let corners: BTreeSet<usize> = face.loops.iter().flatten().map(|t| t.v0).collect();
        for j in 0..faces.len() {
            if j == i || face.surface == faces[j].surface || !overlap(&boxes[i], &boxes[j]) {
                continue;
            }
            for &v in &corners {
                let p = pool[v];
                if csi::signed_distance(&faces[j].surface, p).abs() <= tol::LINEAR
                    && !matches!(doms[j].locate(p), Where::Outside)
                {
                    let list = seeds.entry((i.min(j), i.max(j))).or_default();
                    if !list.contains(&v) {
                        list.push(v);
                    }
                }
            }
        }
    }
    // Where an edge of one face crosses an edge of another, the two faces meet at a point on both
    // their boundaries: an edge's root on the other's surface falls at that surface's own edge
    // there, in it or a hair past it, so the point is solved on the two edges.
    {
        let list: Vec<usize> = used
            .iter()
            .copied()
            .filter(|k| pieces[*k].curve.is_some())
            .collect();
        let bbs: Vec<Aabb> = list
            .iter()
            .map(|&k| {
                let pg = &pieces[k];
                let c = pg
                    .curve
                    .as_ref()
                    .map(|c| crate::boolean::curve_bbox(c, pg.range));
                padded(&c.unwrap_or(Aabb::EMPTY), tol::LINEAR)
            })
            .collect();
        let apart = |i: usize, j: usize| i != j && faces[i].surface != faces[j].surface;
        // The pairs to search.
        let mut jobs: Vec<Pair> = Vec::new();
        for (x, &k) in list.iter().enumerate() {
            for (y, &m) in list.iter().enumerate().skip(x + 1) {
                let (ok, om) = (&owners[&k], &owners[&m]);
                if !overlap(&bbs[x], &bbs[y])
                    || ok.iter().any(|i| om.contains(i))
                    || !ok.iter().any(|&i| om.iter().any(|&j| apart(i, j)))
                {
                    continue;
                }
                let (Some(ck), Some(cm)) = (pieces[k].curve.as_deref(), pieces[m].curve.as_deref())
                else {
                    continue;
                };
                // Two pieces of one curve lie along it: they meet only where one ends.
                if *ck == *cm {
                    continue;
                }
                jobs.push((k, m, ck, pieces[k].range, cm, pieces[m].range));
            }
        }
        let mut all: Vec<((usize, usize), Vec<pierce::Met>)> = Vec::new();
        {
            for &(k, m, ck, rk, cm, rm) in &jobs {
                let met = match pierce::meetings(ck, rk, cm, rm) {
                    pierce::Meet::At(found) => found,
                    // Edges that run along each other meet at no point of their own: an end of
                    // the stretch they share is a vertex of one or the other.
                    pierce::Meet::Along => Vec::new(),
                    pierce::Meet::Unread => csi::curve_curve(ck, rk, cm, rm)
                        .into_iter()
                        .map(|q| pierce::Met {
                            at: q,
                            ends: (q, q),
                        })
                        .collect(),
                };
                all.push(((k, m), met));
            }
        }
        {
            for ((k, m), met) in all {
                let (ok, om) = (&owners[&k], &owners[&m]);
                let (pk, pm) = (pieces[k].clone(), pieces[m].clone());
                let (Some(ck), Some(cm)) = (pk.curve.clone(), pm.curve.clone()) else {
                    continue;
                };
                for met in met {
                    let q = met.at;
                    if reach.holds(q) {
                        continue;
                    }
                    // Two edges that leave a vertex they share run within the tolerance of each
                    // other for a stretch: a meeting whose stretch reaches it is that vertex.
                    let banded = [pk.v0, pk.v1]
                        .into_iter()
                        .filter(|w| *w == pm.v0 || *w == pm.v1)
                        .any(|w| {
                            [met.ends.0, met.ends.1]
                                .iter()
                                .any(|e| e.dist(pool[w]) <= tol::LINEAR)
                        });
                    if banded {
                        continue;
                    }
                    let v = vertex(&mut pool, q);
                    for (pg, c, id) in [(&pk, &ck, k), (&pm, &cm, m)] {
                        if v != pg.v0 && v != pg.v1 {
                            let t = csi::curve_distance(c, pg.range, pool[v]).1;
                            let ts = cuts.entry(id).or_default();
                            if !ts.iter().any(|&u| c.eval(u).dist(pool[v]) <= tol::LINEAR) {
                                ts.push(t);
                            }
                        }
                    }
                    for &i in ok {
                        for &j in om.iter().filter(|&&j| apart(i, j)) {
                            let seeded = seeds.entry((i.min(j), i.max(j))).or_default();
                            if !seeded.contains(&v) {
                                seeded.push(v);
                            }
                        }
                    }
                }
            }
        }
    }
    // Where an edge of one face passes through another face on the same surface, on another sheet
    // of it: a point of the surface's crossing with itself (`fold::crossings`).
    let mut sheet_seeds: HashMap<(usize, usize), Vec<SheetSeed>> = HashMap::default();
    // Each pair's pinches: the vertex, its parameter, and the line its two sheets leave along.
    let mut pinch_of: HashMap<(usize, usize), Vec<Pinched>> = HashMap::default();
    // The searches are set up first, and what they find is taken up in their order.
    let mut jobs: Vec<Fold> = Vec::new();
    for &k in &used {
        let pg = &pieces[k];
        let Some(curve) = pg.curve.as_deref() else {
            continue;
        };
        let mut sides: Vec<(usize, &Trim)> = Vec::new();
        for &i in &owners[&k] {
            if sides.iter().all(|s| s.0 != i) {
                sides.extend(
                    faces[i]
                        .loops
                        .iter()
                        .flatten()
                        .filter(|t| t.piece == k)
                        .map(|t| (i, t)),
                );
            }
        }
        for (i, tr) in sides {
            let Surface::Nurbs(n) = &faces[i].surface else {
                continue;
            };
            if open[&k].is_empty() {
                continue;
            }
            for j in 0..faces.len() {
                if faces[j].surface != faces[i].surface {
                    continue;
                }
                let image = images.of(i, tr);
                let discs: Vec<pinch::Disc> = pinches
                    .iter()
                    .filter(|&&v| pg.v0 == v || pg.v1 == v)
                    .filter_map(|&v| {
                        let edge = image.as_ref()?.edge(doms[i].own_uv(pool[v]))?;
                        pinch::reach(n, edge.end, pool[v], &edge)
                    })
                    .collect();
                jobs.push(Fold {
                    k,
                    j,
                    surface: n,
                    curve,
                    range: pg.range,
                    ends: [pool[pg.v0], pool[pg.v1]],
                    plane: image.as_ref().and_then(Image::curve),
                    pad: image.as_ref().map_or(0.0, Image::pad),
                    image,
                    discs,
                });
            }
        }
    }
    let mut searched = Vec::with_capacity(jobs.len());
    {
        for job in &jobs {
            let (k, n, curve, range) = (job.k, job.surface, job.curve, job.range);
            let dom = &doms[job.j];
            let open_boxes = &piece_boxes[&k];
            let reach_box = crate::boolean::curve_bbox(curve, range);
            let image = &job.image;
            // The edge's part within the tolerance of an end is that end, a vertex its faces
            // hold already, which meets a face where the vertex does: a patch wholly that near
            // one holds no part of the edge to search.
            let at_end = |bb: &Aabb| {
                job.ends.iter().any(|v| {
                    let far = |k: usize| (bb.min[k] - v[k]).abs().max((bb.max[k] - v[k]).abs());
                    far(0).hypot(far(1)).hypot(far(2)) <= tol::LINEAR
                })
            };
            let on_edge = fold::Part {
                patch: &|b: &Bezier| {
                    let bb = b.bbox();
                    overlap(&bb, &reach_box)
                        && open_boxes.iter().any(|o| overlap(&bb, o))
                        && !buried(&bb)
                        && !at_end(&bb)
                        && csi::curve_distance(curve, range, bb.center()).0
                            <= 0.5 * bb.diagonal() + tol::LINEAR
                        && image.as_ref().is_none_or(|im| im.meets(b.lo, b.hi))
                },
                at: &|uv: Vec2| {
                    let (d, t) = csi::curve_distance(curve, range, dom.surface.eval(uv.x, uv.y));
                    d <= tol::LINEAR && in_open(k, t)
                },
                curve: Some((curve, range)),
                plane: job.plane.as_ref().map(|(c, r)| (c, *r, job.pad)),
            };
            let in_face = fold::Part {
                patch: &|b: &Bezier| {
                    b.lo.x <= dom.hi.x
                        && dom.lo.x <= b.hi.x
                        && b.lo.y <= dom.hi.y
                        && dom.lo.y <= b.hi.y
                        && !buried(&b.bbox())
                },
                at: &|uv: Vec2| dom.winding(uv) != 0,
                curve: None,
                plane: None,
            };
            let inside = |b: &Bezier, d: &pinch::Disc, r: f64| d.holds_box(b.lo, b.hi, r);
            let known = |p: &Bezier, q: &Bezier| {
                let traced = job.discs.iter().any(|d| {
                    (inside(p, d, d.near) && inside(q, d, d.far))
                        || (inside(q, d, d.near) && inside(p, d, d.far))
                });
                // A patch reaching into a disc is split on, so its parts fall inside the disc or
                // apart from the pinch, where the search settles them.
                let about = job
                    .discs
                    .iter()
                    .any(|d| d.meets_box(p.lo, p.hi, d.far) || d.meets_box(q.lo, q.hi, d.far));
                // Along an edge of the domain where the derivative drops to rank one, the sheet
                // folds over onto itself only within the tolerance of that edge.
                let traced = traced || still::clear(n, p, q);
                match (traced, about) {
                    (true, _) => fold::Known::Traced,
                    (_, true) => fold::Known::Deeper,
                    _ => fold::Known::Open,
                }
            };
            searched.push(fold::crossings(n, &on_edge, &in_face, true, &known));
        }
    }
    let mut searched = searched.into_iter();
    for &k in &used {
        let pg = pieces[k].clone();
        let Some(curve) = pg.curve.clone() else {
            continue;
        };
        // Each side of the piece: a face it bounds, and its trim there (a seam's two, one each
        // side of the face).
        let mut sides: Vec<(usize, &Trim)> = Vec::new();
        for &i in &owners[&k] {
            if sides.iter().all(|s| s.0 != i) {
                sides.extend(
                    faces[i]
                        .loops
                        .iter()
                        .flatten()
                        .filter(|t| t.piece == k)
                        .map(|t| (i, t)),
                );
            }
        }
        for (i, tr) in sides {
            let Surface::Nurbs(n) = &faces[i].surface else {
                continue;
            };
            if open[&k].is_empty() {
                continue;
            }
            // Through any face on the sheet, its own too: a face can pass through itself.
            for j in 0..faces.len() {
                if faces[j].surface != faces[i].surface {
                    continue;
                }
                let image = images.of(i, tr);
                let key = (i.min(j), i.max(j));
                // Both within a disc about a pinch the edge passes through, where the sheets meet
                // only at the pinch (`pinch::reach`).
                let certified: Vec<(usize, pinch::Disc)> = pinches
                    .iter()
                    .filter(|&&v| pg.v0 == v || pg.v1 == v)
                    .filter_map(|&v| {
                        let edge = image.as_ref()?.edge(doms[i].own_uv(pool[v]))?;
                        let r = pinch::reach(n, edge.end, pool[v], &edge)?;
                        Some((v, r))
                    })
                    .collect();
                let discs: Vec<&pinch::Disc> = certified.iter().map(|c| &c.1).collect();
                // A pinch is a corner of the two faces its curve leaves between: of two faces,
                // not of one against itself.
                for &v in pinches.iter().filter(|&&v| {
                    let corner = |f: usize| faces[f].loops.iter().flatten().any(|t| t.v0 == v);
                    i != j && corner(i) && corner(j)
                }) {
                    let list = pinch_of.entry(key).or_default();
                    let at = match list.iter().position(|h| h.v == v) {
                        Some(at) => at,
                        None => {
                            let w = doms[i].own_uv(pool[v]);
                            let k = kernel(&faces[i].surface, w);
                            list.push(Pinched {
                                v,
                                w,
                                k,
                                near: f64::INFINITY,
                                step: k,
                            });
                            list.len() - 1
                        }
                    };
                    // The least room any edge through the pinch leaves about it.
                    if pg.v0 != v && pg.v1 != v {
                        continue;
                    }
                    let room = certified
                        .iter()
                        .find(|c| c.0 == v)
                        .map_or(0.0, |c| c.1.near);
                    if let Some((_, d)) = certified.iter().find(|c| c.0 == v) {
                        list[at].w = d.w;
                        list[at].k = kernel(&faces[i].surface, d.w);
                        list[at].step = d.along();
                    }
                    list[at].near = list[at].near.min(room);
                }
                let found = searched.next().expect("a search for each side and face");
                let found = found.map_err(|u| {
                    Error::Unsupported(format!(
                        "could not decide where a swept sheet passes through itself near \
                         ({:.6}, {:.6}, {:.6})",
                        u.at.x, u.at.y, u.at.z
                    ))
                })?;
                for x in found {
                    let t = csi::curve_distance(&curve, pg.range, x.p).1;
                    let own = tr.uv(&faces[i].surface, t, tr.uv0);
                    // Within a pinch's disc the sheets meet only at the pinch: a meeting found
                    // there, within the tolerance, is the pinch.
                    if discs
                        .iter()
                        .any(|d| d.holds(own, d.near) && d.holds(x.second, d.far))
                    {
                        continue;
                    }
                    // The edge's own place on the sheet is not another sheet met there.
                    let turned = |uv: Vec2| {
                        let turn = |x: f64, to: f64, per: Option<f64>| {
                            per.map_or(x, |p| x + p * ((to - x) / p).round())
                        };
                        Vec2::new(
                            turn(uv.x, own.x, n.u_period()),
                            turn(uv.y, own.y, n.v_period()),
                        )
                    };
                    if fold::one_place(n, own, turned(x.second)) {
                        continue;
                    }
                    let v = match [pg.v0, pg.v1]
                        .into_iter()
                        .find(|&v| pool[v].dist(x.p) <= tol::LINEAR)
                    {
                        Some(v) => v,
                        None => {
                            cuts.entry(k).or_default().push(t);
                            vertex(&mut pool, x.p)
                        }
                    };
                    let (key, hint) = if i < j {
                        ((i, j), (v, own, x.second))
                    } else {
                        ((j, i), (v, x.second, own))
                    };
                    let list = sheet_seeds.entry(key).or_default();
                    if !list.iter().any(|h| h.0 == v) {
                        list.push(hint);
                    }
                    // The piece's other faces, off this sheet, cross `j` there too.
                    for &o in owners[&k].iter().filter(|&&o| o != i) {
                        if faces[o].surface != faces[j].surface {
                            let list = seeds.entry((j.min(o), j.max(o))).or_default();
                            if !list.contains(&v) {
                                list.push(v);
                            }
                        }
                    }
                }
            }
        }
    }
    let subs = split_pieces(&mut pool, &mut pieces, &used, &mut cuts);
    // Step 2: the curves where faces cross, traced from the points solved on both.
    let mut stretches: Vec<Stretch> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = seeds.keys().copied().collect();
    pairs.sort_unstable();
    // A curve the body buries all along bounds nothing: it is walked from the vertices the body
    // does not reach into.
    let surfaces: Vec<&Surface> = faces.iter().map(|f| &f.surface).collect();
    let traces: Vec<Trace> = pairs
        .iter()
        .filter_map(|&(a, b)| {
            let vs = &seeds[&(a, b)];
            let starts: Vec<usize> = vs
                .iter()
                .copied()
                .filter(|&v| !reach.holds(pool[v]))
                .collect();
            (!starts.is_empty())
                .then(|| Trace::new(&faces, &doms, &pool, &subs, &contacts, (a, b), vs, &starts))
        })
        .collect();
    let traced: Vec<_> = traces
        .iter()
        .map(|trace| trace.run(&surfaces, &doms, &boxes, &pool, reach))
        .collect::<Result<_>>()?;
    let base = pool.len();
    for (trace, found) in traces.iter().zip(traced) {
        stretches.extend(take_up(&mut pool, base, trace.walk.faces, found));
    }
    drop(traces);
    let mut sheet_pairs: Vec<(usize, usize)> =
        sheet_seeds.keys().chain(pinch_of.keys()).copied().collect();
    sheet_pairs.sort_unstable();
    sheet_pairs.dedup();
    for (a, b) in sheet_pairs {
        let traced = trace_sheet(
            &faces,
            &doms,
            &boxes,
            &pool,
            (a, b),
            sheet_seeds.get(&(a, b)).map_or(&[], |v| v.as_slice()),
            pinch_of.get(&(a, b)).map_or(&[], |v| v.as_slice()),
        );
        stretches.extend(traced?);
    }
    stretches.extend(pinch_crossings(&faces, &doms, &pool, pinches, &stretches)?);
    // Step 3: where a crossing curve passes through a third face. The point is on the curves of
    // all three pairs of the faces: a pair with no curve through it, none of its own vertices
    // being clear of the body, is walked from there.
    let mut tried: BTreeSet<((usize, usize), usize)> = BTreeSet::new();
    let mut thirds: Vec<Thirds> = Vec::new();
    let mut stretches = loop {
        let (split, triples) = split_at_thirds(
            &faces,
            &doms,
            &boxes,
            &mut pool,
            stretches.clone(),
            &mut thirds,
        )?;
        let mut more = false;
        for (v, three) in triples {
            if reach.holds(pool[v]) {
                continue;
            }
            for (x, y) in [(0, 1), (0, 2), (1, 2)] {
                let (a, b) = (three[x].min(three[y]), three[x].max(three[y]));
                if a == b
                    || faces[a].surface == faces[b].surface
                    || split
                        .iter()
                        .any(|st| st.faces == (a, b) && (st.ends.0 == v || st.ends.1 == v))
                    || !tried.insert(((a, b), v))
                {
                    continue;
                }
                let vs = seeds.entry((a, b)).or_default();
                if !vs.contains(&v) {
                    vs.push(v);
                }
                let found = Trace::new(&faces, &doms, &pool, &subs, &contacts, (a, b), vs, &[v])
                    .run(&surfaces, &doms, &boxes, &pool, reach)?;
                let base = pool.len();
                let traced = take_up(&mut pool, base, (a, b), found);
                more |= !traced.is_empty();
                stretches.extend(traced);
            }
        }
        if !more {
            break split;
        }
    };
    // A stretch the body buries has buried face on both sides: it bounds nothing.
    stretches.retain(|st| !reach.holds(st.curve.eval(0.5 * (st.range.0 + st.range.1))));
    // Step 4: each face split along its crossing curves, keeping what the body does not reach.
    let mut cuts_of: Vec<Vec<Trim>> = vec![Vec::new(); faces.len()];
    for st in &stretches {
        pieces.push(PieceGeom {
            curve: Some(st.curve.clone()),
            range: st.range,
            v0: st.ends.0,
            v1: st.ends.1,
            tol: tol::LINEAR,
        });
        let piece = pieces.len() - 1;
        for (side, f) in [st.faces.0, st.faces.1].into_iter().enumerate() {
            let (p0, p1) = (pool[st.ends.0], pool[st.ends.1]);
            let s = &faces[f].surface;
            // The samples' own parameters, solved on the face's surface, in order along the
            // curve: each the turn of a periodic parameter nearest the last, the whole in the
            // face's own turn.
            let uvs: Option<Vec<Vec2>> = st.sheets.as_ref().map(|h| {
                let mut uvs: Vec<Vec2> = h
                    .iter()
                    .map(|x| if side == 0 { x.1 } else { x.2 })
                    .collect();
                let mid = uvs.len() / 2;
                if let Some(per) = s.u_period() {
                    for k in 1..uvs.len() {
                        uvs[k].x += per * ((uvs[k - 1].x - uvs[k].x) / per).round();
                    }
                    let centre = 0.5 * (doms[f].lo.x + doms[f].hi.x);
                    let turn = per * ((centre - uvs[mid].x) / per).round();
                    uvs.iter_mut().for_each(|uv| uv.x += turn);
                }
                if let Some(per) = s.v_period() {
                    for k in 1..uvs.len() {
                        uvs[k].y += per * ((uvs[k - 1].y - uvs[k].y) / per).round();
                    }
                    let centre = 0.5 * (doms[f].lo.y + doms[f].hi.y);
                    let turn = per * ((centre - uvs[mid].y) / per).round();
                    uvs.iter_mut().for_each(|uv| uv.y += turn);
                }
                uvs
            });
            // An end on the face's own boundary has the boundary's parameters there: beside a
            // line where the surface folds one point's parameters are settled only to the root
            // of what its place is, and the face's regions are joined at the boundary's.
            let uvs = uvs.map(|mut uvs| {
                let own = |v: usize, walked: Vec2| {
                    faces[f]
                        .loops
                        .iter()
                        .flatten()
                        .flat_map(|tr| cut_trim(s, tr, &subs[&tr.piece]))
                        .flat_map(|(t, _)| [(t.v0, t.uv0), (t.v1, t.uv1)])
                        .filter(|&(w, uv)| {
                            w == v && s.eval(uv.x, uv.y).dist(pool[v]) <= tol::LINEAR
                        })
                        .map(|(_, uv)| uv)
                        .min_by(|x, y| (*x - walked).norm().total_cmp(&(*y - walked).norm()))
                        // Across a seam, or on another sheet, the boundary's image is not the
                        // curve's: it is where the way between the two keeps to one point.
                        .filter(|uv| match s {
                            Surface::Nurbs(n) => fold::one_place(n, *uv, walked),
                            _ => false,
                        })
                        .unwrap_or(walked)
                };
                let last = uvs.len() - 1;
                uvs[0] = own(st.ends.0, uvs[0]);
                uvs[last] = own(st.ends.1, uvs[last]);
                uvs
            });
            let (map, uv0, uv1) = match uvs {
                // On a spline surface, which may pass through itself, the curve's image is drawn
                // through them: a point's projection could fall on another sheet.
                Some(uvs) if matches!(s, Surface::Nurbs(_)) => {
                    let spline = fit_spline(s, &st.curve, st.range, &uvs).ok_or_else(|| {
                        Error::Numerical(
                            "a swept sheet's crossing with itself has no image on it".into(),
                        )
                    })?;
                    (UvMap::Spline(Rc::new(spline)), uvs[0], uvs[uvs.len() - 1])
                }
                // Elsewhere its ends' say which side of a seam it ends on.
                Some(uvs) => (UvMap::Projected, uvs[0], uvs[uvs.len() - 1]),
                None => (UvMap::Projected, doms[f].own_uv(p0), doms[f].own_uv(p1)),
            };
            cuts_of[f].push(Trim {
                piece,
                forward: true,
                curve: Some(st.curve.clone()),
                pole: p0,
                t0: st.range.0,
                t1: st.range.1,
                map,
                uv0,
                uv1,
                v0: st.ends.0,
                v1: st.ends.1,
            });
        }
    }
    for c in &contacts {
        let Some(sub) = subs[&c.piece]
            .iter()
            .find(|u| (u.v0, u.v1) == c.ends || (u.v1, u.v0) == c.ends)
        else {
            continue;
        };
        let s = &faces[c.face].surface;
        let Some(curve) = pieces[sub.piece].curve.clone() else {
            continue;
        };
        let mut feet = c.feet.clone();
        feet.sort_by(|x, y| x.0.total_cmp(&y.0));
        let uvs: Vec<Vec2> = feet.iter().map(|x| x.1).collect();
        let range = (sub.range.0.min(sub.range.1), sub.range.0.max(sub.range.1));
        let map = if matches!(s, Surface::Nurbs(_)) {
            let spline = fit_spline(s, &curve, range, &uvs).ok_or_else(|| {
                Error::Numerical("an edge lying in a swept face has no image on it".into())
            })?;
            UvMap::Spline(Rc::new(spline))
        } else {
            UvMap::Projected
        };
        cuts_of[c.face].push(Trim {
            piece: sub.piece,
            forward: true,
            curve: Some(curve),
            pole: pool[sub.v0],
            t0: sub.range.0,
            t1: sub.range.1,
            map,
            uv0: if sub.v0 == c.ends.0 {
                uvs[0]
            } else {
                uvs[uvs.len() - 1]
            },
            uv1: if sub.v0 == c.ends.0 {
                uvs[uvs.len() - 1]
            } else {
                uvs[0]
            },
            v0: sub.v0,
            v1: sub.v1,
        });
    }
    let mut out: Vec<OutFace> = Vec::new();
    for (i, face) in faces.iter().enumerate() {
        let s = &face.surface;
        let boundary: Vec<Vec<Trim>> = face
            .loops
            .iter()
            .map(|l| {
                l.iter()
                    .flat_map(|tr| cut_trim(s, tr, &subs[&tr.piece]))
                    .map(|(t, _)| t)
                    .collect()
            })
            .collect();
        let cut = std::mem::take(&mut cuts_of[i]);
        let regions = if cut.is_empty() {
            vec![boundary]
        } else {
            arrange::split(
                s,
                face.reversed,
                boundary,
                cut,
                &|_| tol::LINEAR,
                &|_| false,
                &|_| false,
            )?
        };
        for loops in regions {
            let dom = Domain::new(s.clone(), face.reversed, loops.clone());
            let uv = dom.interior_point().ok_or_else(|| {
                Error::Numerical("a piece of a swept face cut where faces cross is empty".into())
            })?;
            let held = reach.holds(s.eval(uv.x, uv.y));
            if held {
                continue;
            }
            let mut kept = face.clone();
            kept.loops = loops;
            out.push(kept);
        }
    }
    let vtol = vec![tol::LINEAR; pool.len()];
    sew::assemble(out, &pool, &vtol, &pieces)
}

use crate::topo::Brep;

/// A stretch of a piece that lies in a face it does not bound, between two vertices: the edge's
/// parameters there with its feet on the face's surface.
struct Contact {
    piece: usize,
    face: usize,
    ends: (usize, usize),
    feet: Vec<(f64, Vec2)>,
}

/// The end of the piece that is not `v`.
fn other_end(pg: &PieceGeom, v: usize) -> usize {
    if v == pg.v0 { pg.v1 } else { pg.v0 }
}

/// Where the curve, leaving the surface `s` at `from` tangent to it with its foot at `uv`, parts
/// from it by half the tolerance on its way to `to`, and its feet on the way there: `None` where
/// it keeps nearer than that to the end, or parts within the resolved length. The feet follow
/// the curve from `uv`, each from the last, so on a surface that passes through itself they keep
/// to the sheet the curve left on; the parting is closed in on by halving between a parameter
/// whose foot is nearer than half the tolerance and one whose foot is not.
fn contact(
    curve: &Curve,
    (from, to): (f64, f64),
    s: &Surface,
    uv: Vec2,
) -> Option<(f64, Vec<(f64, Vec2)>)> {
    let part = 0.5 * tol::LINEAR;
    let foot = |t: f64, hint: Vec2| {
        let q = curve.eval(t);
        let w = s.project_near(q, hint);
        (w, s.eval(w.x, w.y).dist(q))
    };
    let length = curve.eval(from).dist(curve.eval(to));
    if length < tol::RESOLVED {
        return None;
    }
    // Steps of a quarter of the resolved length: a stretch shorter than that is no contact.
    let steps = (4.0 * length / tol::RESOLVED).ceil();
    let step = (to - from) / steps;
    let mut feet = vec![(from, uv)];
    let mut near = (from, uv);
    let mut far = None;
    for k in 1..=steps as usize {
        let t = if k == steps as usize {
            to
        } else {
            from + step * k as f64
        };
        let (w, gap) = foot(t, near.1);
        if gap > part {
            far = Some(t);
            break;
        }
        near = (t, w);
        feet.push(near);
    }
    let mut far = far?;
    while (far - near.0).abs() > 1e-12 * (to - from).abs() {
        let mid = 0.5 * (near.0 + far);
        if mid == near.0 || mid == far {
            break;
        }
        let (w, gap) = foot(mid, near.1);
        if gap > part {
            far = mid;
        } else {
            near = (mid, w);
        }
    }
    if near.0 != feet[feet.len() - 1].0 {
        feet.push(near);
    }
    (curve.eval(from).dist(curve.eval(near.0)) >= tol::RESOLVED).then_some((near.0, feet))
}

/// The most halvings [`open_ranges`] makes of a piece, and the most of a stretch whose middle
/// the body does not bury. More prove more of it buried and cost more questions of the body's
/// reach; none changes what is found, only how much is searched.
const OPEN_DEPTH: usize = 10;
const OPEN_BARE: usize = 4;

/// The stretches of `curve` over `range` the body is not proved to bury, in order, neighbours
/// joined. A stretch is buried where the body reaches its middle deeper than the stretch's box
/// is wide: the depth changes no faster than the point moves, so it is past the hair all along.
/// A stretch not proved so is halved, [`OPEN_DEPTH`] times at most, and [`OPEN_BARE`] where its
/// middle is not buried at all.
pub(super) fn open_ranges(curve: &Curve, range: (f64, f64), reach: &Reach) -> Vec<(f64, f64)> {
    fn go(curve: &Curve, r: (f64, f64), depth: usize, reach: &Reach, out: &mut Vec<(f64, f64)>) {
        let wide = crate::boolean::curve_bbox(curve, r).diagonal();
        let mid = 0.5 * (r.0 + r.1);
        let at = curve.eval(mid);
        if reach.deeper_than(at, wide + reach.hair) {
            return;
        }
        if depth == OPEN_DEPTH || (depth >= OPEN_BARE && !reach.holds(at)) {
            match out.last_mut() {
                Some(last) if last.1 == r.0 => last.1 = r.1,
                _ => out.push(r),
            }
            return;
        }
        go(curve, (r.0, mid), depth + 1, reach, out);
        go(curve, (mid, r.1), depth + 1, reach, out);
    }
    let mut out = Vec::new();
    go(curve, range, 0, reach, &mut out);
    out
}

fn overlap(a: &Aabb, b: &Aabb) -> bool {
    !a.is_empty() && !b.is_empty() && (0..3).all(|k| a.min[k] <= b.max[k] && b.min[k] <= a.max[k])
}

/// The vertex at `p`: one already in `pool` within the tolerance of it, or a new one.
fn vertex(pool: &mut Vec<Point3>, p: Point3) -> usize {
    match pool.iter().position(|q| q.dist(p) <= tol::LINEAR) {
        Some(v) => v,
        None => {
            pool.push(p);
            pool.len() - 1
        }
    }
}

/// Each used piece as the stretches its cuts leave of it, every stretch a piece of its own.
fn split_pieces(
    pool: &mut Vec<Point3>,
    pieces: &mut Vec<PieceGeom>,
    used: &BTreeSet<usize>,
    cuts: &mut HashMap<usize, Vec<f64>>,
) -> HashMap<usize, Vec<Sub>> {
    let mut out: HashMap<usize, Vec<Sub>> = HashMap::default();
    for &k in used {
        let pg = pieces[k].clone();
        let mut ts = cuts.remove(&k).unwrap_or_default();
        ts.sort_by(f64::total_cmp);
        let Some(curve) = pg.curve.clone() else {
            out.insert(
                k,
                vec![Sub {
                    range: pg.range,
                    piece: k,
                    v0: pg.v0,
                    v1: pg.v1,
                    held: false,
                }],
            );
            continue;
        };
        let mut stops: Vec<(f64, usize)> = vec![(pg.range.0, pg.v0)];
        for t in ts {
            let v = vertex(pool, curve.eval(t));
            if stops.last().is_some_and(|s| s.1 == v) || v == pg.v1 {
                continue;
            }
            stops.push((t, v));
        }
        stops.push((pg.range.1, pg.v1));
        if stops.len() == 2 {
            out.insert(
                k,
                vec![Sub {
                    range: pg.range,
                    piece: k,
                    v0: pg.v0,
                    v1: pg.v1,
                    held: false,
                }],
            );
            continue;
        }
        let subs = stops
            .windows(2)
            .map(|w| {
                pieces.push(PieceGeom {
                    curve: Some(curve.clone()),
                    range: (w[0].0, w[1].0),
                    v0: w[0].1,
                    v1: w[1].1,
                    tol: pg.tol,
                });
                Sub {
                    range: (w[0].0, w[1].0),
                    piece: pieces.len() - 1,
                    v0: w[0].1,
                    v1: w[1].1,
                    held: false,
                }
            })
            .collect();
        out.insert(k, subs);
    }
    out
}

/// A walk of the curve where two faces cross: the faces, where it starts, with the parameters
/// there on each, and the points solved on both faces' boundaries.
struct Walk {
    faces: (usize, usize),
    seeds: Vec<(Point3, Option<UvPair>)>,
    known: Vec<Point3>,
}

impl Walk {
    /// The walk of faces `a` and `b` from the vertices `starts` among `vs`.
    fn new(
        doms: &[Domain],
        pool: &[Point3],
        (a, b): (usize, usize),
        vs: &[usize],
        starts: &[usize],
    ) -> Walk {
        Walk {
            faces: (a, b),
            seeds: starts
                .iter()
                .map(|&v| {
                    (
                        pool[v],
                        Some((doms[a].own_uv(pool[v]), doms[b].own_uv(pool[v]))),
                    )
                })
                .collect(),
            known: vs.iter().map(|&v| pool[v]).collect(),
        }
    }

    /// The branches walked, among the faces' domains `doms`.
    fn run(
        &self,
        faces: &[&Surface],
        doms: &[Domain],
        boxes: &[Aabb],
    ) -> Result<Vec<march::WalkedBranch>> {
        let (a, b) = self.faces;
        let region = padded(&meet(&boxes[a], &boxes[b]), tol::LINEAR);
        // A walk ends where it leaves either face: the curve comes back into both only across
        // an edge of one inside the other, where a vertex is solved and another walk starts.
        // The walk's parameters run on across a seam: the face's own turn of them is asked.
        let out_of = |f: usize, p: Point3, uv: Vec2| {
            doms[f].winding(doms[f].shift_into(uv)) == 0 && !doms[f].on_boundary(p)
        };
        let leave = |p: Point3, uv: UvPair| out_of(a, p, uv.0) || out_of(b, p, uv.1);
        let (branches, _) = march::walk_seeded_within(
            &Ctx::NONE,
            faces[a],
            faces[b],
            &region,
            &self.seeds,
            &self.known,
            false,
            Some(&leave),
        )?;
        Ok(branches)
    }
}

/// The tracing of the curve where two faces cross: its walk, the vertices solved on both faces'
/// boundaries, the ends of the edge stretches that lie in either face, the edges the two share,
/// and for each face the ends of its boundary's stretches.
struct Trace<'a> {
    walk: Walk,
    vs: Vec<usize>,
    joined: Vec<(usize, usize)>,
    shared: Vec<(&'a Curve, (f64, f64))>,
    edges: [Vec<(usize, usize)>; 2],
}

/// A stretch as a trace finds it, its ends among the vertices of [`Points`].
struct Raw {
    curve: Curve,
    range: (f64, f64),
    ends: (usize, usize),
    sheets: Vec<(Point3, Vec2, Vec2)>,
}

/// The vertices a trace works among: those of the pool, and after them the ones it adds, which
/// are given their places in the pool when what it found is taken up.
struct Points<'a> {
    pool: &'a [Point3],
    extra: Vec<Point3>,
}

impl Points<'_> {
    fn at(&self, v: usize) -> Point3 {
        match v.checked_sub(self.pool.len()) {
            Some(k) => self.extra[k],
            None => self.pool[v],
        }
    }

    /// As [`vertex`] finds or adds one.
    fn vertex(&mut self, p: Point3) -> usize {
        let all = self.pool.iter().chain(&self.extra);
        match all.clone().position(|q| q.dist(p) <= tol::LINEAR) {
            Some(v) => v,
            None => {
                self.extra.push(p);
                self.pool.len() + self.extra.len() - 1
            }
        }
    }
}

impl<'a> Trace<'a> {
    /// The tracing of faces `a` and `b` from the vertices `starts` among `vs`.
    #[allow(clippy::too_many_arguments)]
    fn new(
        faces: &'a [OutFace],
        doms: &[Domain],
        pool: &[Point3],
        subs: &HashMap<usize, Vec<Sub>>,
        contacts: &[Contact],
        (a, b): (usize, usize),
        vs: &[usize],
        starts: &[usize],
    ) -> Trace<'a> {
        let of = |f: usize| {
            faces[f]
                .loops
                .iter()
                .flatten()
                .map(|t| t.piece)
                .collect::<BTreeSet<_>>()
        };
        let (pa, pb) = (of(a), of(b));
        let edges = |f: usize| -> Vec<(usize, usize)> {
            faces[f]
                .loops
                .iter()
                .flatten()
                .flat_map(|t| match subs.get(&t.piece) {
                    Some(list) => list.iter().map(|u| (u.v0, u.v1)).collect(),
                    None => vec![(t.v0, t.v1)],
                })
                .collect()
        };
        Trace {
            walk: Walk::new(doms, pool, (a, b), vs, starts),
            vs: vs.to_vec(),
            joined: contacts
                .iter()
                .filter(|c| c.face == a || c.face == b)
                .map(|c| c.ends)
                .collect(),
            shared: faces[a]
                .loops
                .iter()
                .flatten()
                .filter(|t| pb.contains(&t.piece) && pa.contains(&t.piece))
                .filter_map(|t| Some((t.curve.as_deref()?, (t.t0.min(t.t1), t.t0.max(t.t1)))))
                .collect(),
            edges: [edges(a), edges(b)],
        }
    }

    /// The curve walked and cut into its stretches, with the vertices added after `pool`'s.
    fn run(
        &self,
        surfaces: &[&Surface],
        doms: &[Domain],
        boxes: &[Aabb],
        pool: &[Point3],
        reach: &Reach,
    ) -> Result<(Vec<Point3>, Vec<Raw>)> {
        let branches = self.walk.run(surfaces, doms, boxes)?;
        trace_pair(self, surfaces, doms, pool, branches, reach)
    }
}

/// What a trace found, taken up: its new vertices given their places in `pool`, and its
/// stretches between them. `base` is how many vertices the pool held when the trace ran.
fn take_up(
    pool: &mut Vec<Point3>,
    base: usize,
    faces: (usize, usize),
    (extra, raws): (Vec<Point3>, Vec<Raw>),
) -> Vec<Stretch> {
    let placed: Vec<usize> = extra.into_iter().map(|x| vertex(pool, x)).collect();
    let real = |v: usize| v.checked_sub(base).map_or(v, |k| placed[k]);
    raws.into_iter()
        .map(|r| Stretch {
            faces,
            curve: Rc::new(r.curve),
            range: r.range,
            ends: (real(r.ends.0), real(r.ends.1)),
            sheets: Some(Rc::new(r.sheets)),
        })
        .filter(|st| st.ends.0 != st.ends.1)
        .collect()
}

/// The stretches of the curve where the trace's faces cross that lie in both, each between two
/// of the vertices solved on both faces' boundaries, cut from the `branches` walked along it.
fn trace_pair(
    job: &Trace,
    surfaces: &[&Surface],
    doms: &[Domain],
    pool: &[Point3],
    branches: Vec<march::WalkedBranch>,
    reach: &Reach,
) -> Result<(Vec<Point3>, Vec<Raw>)> {
    let (a, b) = job.walk.faces;
    let (sa, sb) = (surfaces[a], surfaces[b]);
    let (vs, joined, shared) = (&job.vs, &job.joined, &job.shared);
    let mut points = Points {
        pool,
        extra: Vec::new(),
    };
    let inside = |f: usize, p: Point3| !matches!(doms[f].locate(p), Where::Outside);
    let mut out: Vec<Raw> = Vec::new();
    for br in branches {
        if br.points.len() < 2 {
            continue;
        }
        let (pts, uvs) = closed_onto(sa, sb, &br.points, &br.uvs, vs.iter().map(|&v| pool[v]));
        let (pts, uvs) = (&pts, &uvs);
        // Where along the branch each vertex lies: on the curve the branch follows, in the plane
        // square to the chord at the vertex's foot on it.
        let mut at: Vec<(f64, usize)> = Vec::new();
        for &v in vs {
            if let Some(s) = place_on(sa, sb, pts, points.at(v)) {
                at.push((s, v));
            }
        }
        // A walk that stops where the body buries the curve has gone as far as the curve bounds
        // anything: its end is a vertex, so the stretch up to it is cut where it goes under, at
        // the face that covers it. (An edge it leaves a face across there is buried too, and no
        // vertex is solved on a buried edge.)
        for (s, x) in [(0.0, pts[0]), (arc(pts), pts[pts.len() - 1])] {
            if at.iter().all(|&(_, v)| points.at(v).dist(x) > tol::LINEAR) && reach.holds(x) {
                at.push((s, points.vertex(x)));
            }
        }
        at.sort_by(|x, y| x.0.total_cmp(&y.0));
        at.dedup_by(|x, y| x.1 == y.1);
        for w in at.windows(2) {
            let ((s0, v0), (s1, v1)) = (w[0], w[1]);
            if v0 == v1 {
                continue;
            }
            let mid = exact_at(sa, sb, (pts, uvs), shared, 0.5 * (s0 + s1));
            if !(inside(a, mid) && inside(b, mid)) {
                continue;
            }
            // A stretch along an edge of a face's own boundary, between that edge's ends, is the
            // edge, already in its loop.
            let copy = |f: usize, edges: &[(usize, usize)]| {
                edges
                    .iter()
                    .any(|&(x, y)| (x, y) == (v0, v1) || (x, y) == (v1, v0))
                    && matches!(doms[f].locate(mid), Where::Boundary)
            };
            if copy(a, &job.edges[0]) || copy(b, &job.edges[1]) {
                continue;
            }
            // Between the ends of an edge's stretch that lies in one of the faces, the curve is
            // that stretch, the face's cut already.
            if joined
                .iter()
                .any(|&(x, y)| (x, y) == (v0, v1) || (x, y) == (v1, v0))
            {
                continue;
            }
            // Along an edge the two faces share they meet by construction: not a crossing. Where
            // they meet at a tiny angle, they lie within the tolerance of each other out to the
            // tolerance over its sine from the edge: a stretch within that band between two of
            // the edge's points is the edge.
            let (ua, ub) = (sa.project(mid), sb.project(mid));
            let sine = sa.normal(ua.x, ua.y).cross(sb.normal(ub.x, ub.y)).norm();
            let on_edge =
                |c: &Curve, r: (f64, f64), p: Point3| csi::curve_distance(c, r, p).0 <= tol::LINEAR;
            if shared.iter().any(|&(c, r)| {
                let d = csi::curve_distance(c, r, mid).0;
                d <= tol::LINEAR
                    || (d * sine <= tol::LINEAR
                        && on_edge(c, r, points.at(v0))
                        && on_edge(c, r, points.at(v1)))
            }) {
                continue;
            }
            if out.iter().any(|o| {
                (o.ends == (v0, v1) || o.ends == (v1, v0))
                    && csi::curve_distance(&o.curve, o.range, mid).0 <= tol::LINEAR
            }) {
                continue;
            }
            let on = |f: f64| exact_at(sa, sb, (pts, uvs), shared, s0 + (s1 - s0) * f);
            // A vertex lies within the tolerance of both surfaces, not on the curve: the fitted
            // curve runs through the curve's own points between its ends at the vertices, and is
            // held to both surfaces between those too.
            let at_s = |f: f64| on(f);
            let (p0, p1) = (points.at(v0), points.at(v1));
            let size = p0.dist(p1).max(tol::LINEAR);
            // A curve where two surfaces cross is within the tolerance where it is within the
            // tolerance of both: where they meet at a tiny angle the crossing itself is settled only
            // to the gap over that angle, and points a hair apart along it scatter across it.
            let gaps = |x: Point3| {
                Point3::new(
                    csi::signed_distance(sa, x),
                    csi::signed_distance(sb, x),
                    0.0,
                )
            };
            let (curve, range) =
                super::super::grazing::fit_exact_lifted(&at_s, (0.0, 1.0), (p0, p1), size, &gaps)
                    .map(|(c, r, _)| (c, r))?;
            // The stretch's points with the parameters the walk reached them at, its ends the
            // vertices at theirs.
            let place = |x: Point3, s: f64| {
                let (k, f) = chord_at(pts, s);
                let lerp = |x: Vec2, y: Vec2| x + (y - x) * f;
                let h = (lerp(uvs[k].0, uvs[k + 1].0), lerp(uvs[k].1, uvs[k + 1].1));
                (x, sa.project_near(x, h.0), sb.project_near(x, h.1))
            };
            let n = pts.len().clamp(2, 64);
            let samples: Vec<(Point3, Vec2, Vec2)> = (0..=n)
                .map(|k| match k {
                    0 => place(p0, s0),
                    k if k == n => place(p1, s1),
                    k => {
                        let f = k as f64 / n as f64;
                        place(on(f), s0 + (s1 - s0) * f)
                    }
                })
                .collect();
            out.push(Raw {
                curve,
                range,
                ends: (v0, v1),
                sheets: samples,
            });
        }
        // A branch that goes on into both faces past its last vertex there crosses a face's
        // boundary where no vertex was solved.
        for &(s, _) in at.first().into_iter().chain(at.last()) {
            for dir in [-1.0, 1.0] {
                let len = arc(pts);
                let beyond = s + dir * step_after(pts, s);
                if beyond <= 0.0 || beyond >= len {
                    continue;
                }
                let q = exact_at(sa, sb, (pts, uvs), shared, beyond);
                let strictly = |f: usize| matches!(doms[f].locate(q), Where::Inside(_));
                let between = at.iter().any(|&(t, _)| (t - s) * dir > 0.0);
                // Beside an edge the two faces share and meet tangent along, the faces lie within
                // the tolerance of each other out to the tolerance over the sine of their angle:
                // a branch there is the edge, not a curve leaving it.
                let (ua, ub) = (sa.project(q), sb.project(q));
                let sine = sa.normal(ua.x, ua.y).cross(sb.normal(ub.x, ub.y)).norm();
                let by_edge = shared
                    .iter()
                    .any(|&(c, r)| csi::curve_distance(c, r, q).0 * sine <= tol::LINEAR);
                if !between && !by_edge && strictly(a) && strictly(b) {
                    return Err(Error::Numerical(format!(
                        "the curve where two swept faces cross leaves them near ({:.6}, {:.6}, \
                         {:.6}) where no vertex was solved",
                        q.x, q.y, q.z
                    )));
                }
            }
        }
    }
    Ok((points.extra, out))
}

/// Whether `p`, a point within the tolerance of both surfaces, is the point `q` of the curve
/// where they cross, as far as the tolerance tells: surfaces crossing at an angle `φ` lie within
/// the tolerance of each other out to the tolerance over `sin φ` from the curve, so a point of
/// both that near, the straight way to which keeps within the tolerance of both, is on the curve
/// there. `on_both` is how far a point lies from the farther of the two.
fn in_band(sine: f64, q: Point3, p: Point3, on_both: &dyn Fn(Point3) -> f64) -> bool {
    q.dist(p) * sine <= tol::LINEAR
        && (1..=4).all(|k| on_both(q.lerp(p, k as f64 / 4.0)) <= 0.5 * tol::LINEAR)
}

/// The sine of the angle two surfaces cross at near `x`.
fn sine_at(a: &Surface, b: &Surface, x: Point3) -> f64 {
    let (ua, ub) = (a.project(x), b.project(x));
    a.normal(ua.x, ua.y).cross(b.normal(ub.x, ub.y)).norm()
}

/// The branch `pts` closed onto a known point of both surfaces just past either end. Where the
/// surfaces touch, a march stalls short of the touching by more than the tolerance, the curve
/// there settled only to a few millionths; where they cross at a small angle, the point a fitted
/// edge of one meets the other at lies along the curve from where the surface's own edge does, by
/// the fit over the angle's sine. A point closes an end when it lies beyond it within the
/// tolerance's band about the curve ([`in_band`]), as `march::stalled_onto` closes a walk.
fn closed_onto(
    a: &Surface,
    b: &Surface,
    pts: &[Point3],
    uvs: &[UvPair],
    known: impl Iterator<Item = Point3> + Clone,
) -> (Vec<Point3>, Vec<UvPair>) {
    let on_both = |x: Point3| {
        let (ua, ub) = (a.project(x), b.project(x));
        a.eval(ua.x, ua.y).dist(x).max(b.eval(ub.x, ub.y).dist(x))
    };
    // The straight way from the end to the point leaves a surface by its length times the sine
    // of its angle with the surface, less than the sine the two surfaces cross at where the way
    // runs along their curve: the band is the wider of the two.
    let leaves = |x: Point3, way: Vec3| {
        let (ua, ub) = (a.project(x), b.project(x));
        way.dot(a.normal(ua.x, ua.y))
            .abs()
            .max(way.dot(b.normal(ub.x, ub.y)).abs())
    };
    let onto = |end: Point3, before: Point3| {
        let dir = (end - before).unit_or_zero();
        let sine = sine_at(a, b, end);
        known
            .clone()
            .filter(|&q| {
                let way = (q - end).unit_or_zero();
                let sine = sine.min(leaves(end, way).max(leaves(q, way)));
                q.dist(end) > tol::LINEAR
                    && (q - end).dot(dir) > 0.0
                    && on_both(q) <= tol::LINEAR
                    && in_band(sine, end, q, &on_both)
            })
            .min_by(|x, y| x.dist(end).total_cmp(&y.dist(end)))
    };
    let n = pts.len();
    let near = |q: Point3, uv: UvPair| (a.project_near(q, uv.0), b.project_near(q, uv.1));
    let (mut out, mut out_uv) = (pts.to_vec(), uvs.to_vec());
    if let Some(q) = onto(pts[n - 1], pts[n - 2]) {
        out.push(q);
        out_uv.push(near(q, uvs[n - 1]));
    }
    if let Some(q) = onto(pts[0], pts[1]) {
        out.insert(0, q);
        out_uv.insert(0, near(q, uvs[0]));
    }
    (out, out_uv)
}

/// Each stretch cut where it passes through a face other than its two, at the point solved on
/// all three surfaces.
fn split_at_thirds(
    faces: &[OutFace],
    doms: &[Domain],
    boxes: &[Aabb],
    pool: &mut Vec<Point3>,
    stretches: Vec<Stretch>,
    known: &mut Vec<Thirds>,
) -> Result<(Vec<Stretch>, Vec<Triple>)> {
    // Where each new stretch meets each face near it.
    let jobs: Vec<Third> = stretches
        .iter()
        .enumerate()
        .skip(known.len())
        .flat_map(|(i, st)| {
            let bb = crate::boolean::curve_bbox(&st.curve, st.range);
            (0..faces.len())
                .filter(move |&c| c != st.faces.0 && c != st.faces.1 && overlap(&bb, &boxes[c]))
                .map(move |c| (i, c, &*st.curve, st.range, &faces[c].surface))
        })
        .collect();
    let mut met: HashMap<(usize, usize), Vec<f64>> = jobs
        .iter()
        .map(|&(i, c, curve, range, surface)| {
            // The roots proved, where the search reads the pair and settles it; where the
            // stretch lies along the surface it does not, and is not asked.
            let proved = match surface {
                Surface::Nurbs(n) if !pierce::along(curve, range, n) => {
                    pierce::roots(curve, range, n)
                }
                _ => None,
            };
            let ts = match proved {
                Some(found) => found.into_iter().map(|x| x.t).collect(),
                None => csi::curve_surface(curve, range, surface).ts,
            };
            ((i, c), ts)
        })
        .collect();
    let mut found: Vec<Vec<(f64, usize)>> = Vec::with_capacity(stretches.len());
    let mut triples: Vec<(usize, [usize; 3])> = Vec::new();
    for (i, st) in stretches.iter().enumerate() {
        // A stretch's own meetings with third faces do not change as others are walked.
        if let Some((ts, three)) = known.get(i) {
            found.push(ts.clone());
            triples.extend(three.iter().copied());
            continue;
        }
        let first = triples.len();
        let mut ts: Vec<(f64, usize)> = Vec::new();
        for c in 0..faces.len() {
            let Some(hits) = met.remove(&(i, c)) else {
                continue;
            };
            for t in hits {
                let p = st.curve.eval(t);
                // On a surface that passes through itself the nearest point can lie on the other
                // sheet, outside the face: the point is in the face where any of its feet is.
                let sc = &faces[c].surface;
                let within = match doms[c].locate(p) {
                    Where::Inside(_) => true,
                    Where::Boundary => false,
                    Where::Outside => sc.project_all(p).iter().any(|uv| {
                        sc.eval(uv.x, uv.y).dist(p) <= tol::LINEAR && doms[c].winding(*uv) != 0
                    }),
                };
                if !within {
                    continue;
                }
                // A meeting at a small angle is settled only to the band where the curve lies
                // within the tolerance of the surface, `LINEAR / sine` long: an end of the
                // stretch on the surface within it is the meeting.
                let sc = &faces[c].surface;
                let uv = sc.project(p);
                let sine = st
                    .curve
                    .d1(t)
                    .1
                    .unit_or_zero()
                    .dot(sc.normal(uv.x, uv.y))
                    .abs();
                let on_c = |v: usize| csi::signed_distance(sc, pool[v]).abs() <= tol::LINEAR;
                if [st.ends.0, st.ends.1].into_iter().any(|v| {
                    let d = pool[v].dist(p);
                    d <= tol::LINEAR
                        || ((sine <= tol::TANGENT || d * sine <= tol::LINEAR) && on_c(v))
                }) {
                    continue;
                }
                let surfs = [
                    &faces[st.faces.0].surface,
                    &faces[st.faces.1].surface,
                    &faces[c].surface,
                ];
                let q = if faces[st.faces.0].surface == faces[st.faces.1].surface {
                    Some(p)
                } else {
                    csi::on_three(surfs, p)
                };
                let q = q.ok_or_else(|| {
                    Error::Numerical(
                        "three swept faces cross at a point not solved on all three".into(),
                    )
                })?;
                let v = vertex(pool, q);
                triples.push((v, [st.faces.0, st.faces.1, c]));
                if v != st.ends.0 && v != st.ends.1 {
                    ts.push((t, v));
                }
            }
        }
        known.push((ts.clone(), triples[first..].to_vec()));
        found.push(ts);
    }
    // A point where three faces cross is one vertex of all three curves where they cross in
    // pairs: solved on one, it cuts the other two where they pass through it.
    for &(v, three) in &triples {
        for (st, ts) in stretches.iter().zip(&mut found) {
            if st.faces.0 == st.faces.1
                || !three.contains(&st.faces.0)
                || !three.contains(&st.faces.1)
                || v == st.ends.0
                || v == st.ends.1
                || ts.iter().any(|x| x.1 == v)
            {
                continue;
            }
            let (d, t) = csi::curve_distance(&st.curve, st.range, pool[v]);
            if d <= tol::LINEAR && t > st.range.0 && t < st.range.1 {
                ts.push((t, v));
            }
        }
    }
    let mut out = Vec::with_capacity(stretches.len());
    for (st, mut ts) in stretches.into_iter().zip(found) {
        ts.sort_by(|x, y| x.0.total_cmp(&y.0));
        ts.dedup_by(|x, y| x.1 == y.1);
        if ts.is_empty() {
            out.push(st);
            continue;
        }
        // Each piece keeps the samples along its own part of the curve, and at a cut the vertex
        // there at the parameters nearest those of the samples either side of it.
        let along: Option<Vec<f64>> = st.sheets.as_ref().map(|h| {
            (0..h.len())
                .map(|k| match k {
                    0 => st.range.0,
                    k if k + 1 == h.len() => st.range.1,
                    k => csi::curve_distance(&st.curve, st.range, h[k].0).1,
                })
                .collect()
        });
        let (sa, sb) = (&faces[st.faces.0].surface, &faces[st.faces.1].surface);
        let sample_at = |t: f64, v: usize| {
            let (h, along) = (st.sheets.as_ref()?, along.as_ref()?);
            if t == st.range.0 {
                return h.first().copied();
            }
            if t == st.range.1 {
                return h.last().copied();
            }
            let k = along.partition_point(|&x| x <= t).clamp(1, h.len() - 1);
            let f = if along[k] > along[k - 1] {
                ((t - along[k - 1]) / (along[k] - along[k - 1])).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let lerp = |x: Vec2, y: Vec2| x + (y - x) * f;
            let q = pool[v];
            Some((
                q,
                sa.project_near(q, lerp(h[k - 1].1, h[k].1)),
                sb.project_near(q, lerp(h[k - 1].2, h[k].2)),
            ))
        };
        let mut from = (st.range.0, st.ends.0);
        for (t, v) in ts
            .into_iter()
            .chain(std::iter::once((st.range.1, st.ends.1)))
        {
            let sheets = (|| {
                let (h, along) = (st.sheets.as_ref()?, along.as_ref()?);
                let mut part = vec![sample_at(from.0, from.1)?];
                part.extend(
                    h.iter()
                        .zip(along)
                        .filter(|&(_, &x)| x > from.0 && x < t)
                        .map(|(x, _)| *x),
                );
                part.push(sample_at(t, v)?);
                Some(Rc::new(part))
            })();
            out.push(Stretch {
                faces: st.faces,
                curve: st.curve.clone(),
                range: (from.0, t),
                ends: (from.1, v),
                sheets,
            });
            from = (t, v);
        }
    }
    Ok((out, triples))
}

fn meet(a: &Aabb, b: &Aabb) -> Aabb {
    Aabb {
        min: Vec3::new(
            a.min.x.max(b.min.x),
            a.min.y.max(b.min.y),
            a.min.z.max(b.min.z),
        ),
        max: Vec3::new(
            a.max.x.min(b.max.x),
            a.max.y.min(b.max.y),
            a.max.z.min(b.max.z),
        ),
    }
}

fn padded(a: &Aabb, d: f64) -> Aabb {
    Aabb {
        min: a.min - Vec3::new(d, d, d),
        max: a.max + Vec3::new(d, d, d),
    }
}

fn arc(pts: &[Point3]) -> f64 {
    pts.windows(2).map(|w| w[0].dist(w[1])).sum()
}

/// The polyline's point at arc length `s`, and the chord it lies on.
fn along(pts: &[Point3], s: f64) -> (Point3, Vec3) {
    let mut left = s.max(0.0);
    for w in pts.windows(2) {
        let l = w[0].dist(w[1]);
        if left <= l || std::ptr::eq(&w[1], &pts[pts.len() - 1]) {
            let f = if l > 0.0 { (left / l).min(1.0) } else { 0.0 };
            return (w[0].lerp(w[1], f), (w[1] - w[0]).unit_or_zero());
        }
        left -= l;
    }
    (pts[pts.len() - 1], Vec3::ZERO)
}

/// The length of the branch's step at arc length `s`: the walk's own resolution there.
fn step_after(pts: &[Point3], s: f64) -> f64 {
    let mut left = s.max(0.0);
    for w in pts.windows(2) {
        let l = w[0].dist(w[1]);
        if left <= l {
            return l;
        }
        left -= l;
    }
    pts.windows(2).last().map_or(0.0, |w| w[0].dist(w[1]))
}

/// The point of the curve the branch follows at its arc length `s`, solved on both surfaces in
/// the plane square to the chord there.
fn exact_at(
    a: &Surface,
    b: &Surface,
    (pts, uvs): (&[Point3], &[UvPair]),
    shared: &[(&Curve, (f64, f64))],
    s: f64,
) -> Point3 {
    let (p, d) = along(pts, s);
    let (k, f) = chord_at(pts, s);
    let lerp = |x: Vec2, y: Vec2| x + (y - x) * f;
    let hint = (lerp(uvs[k].0, uvs[k + 1].0), lerp(uvs[k].1, uvs[k + 1].1));
    // On a surface that passes through itself a start from no parameters can settle on the other
    // sheet: the walk's own parameters keep the point on the branch's.
    // Beside an edge the two faces share and touch at, the plane across the curve meets both the
    // curve and the edge close by: a point on the edge is not the branch's.
    let off_edge = |q: &Point3| {
        shared
            .iter()
            .all(|&(c, r)| csi::curve_distance(c, r, *q).0 > tol::LINEAR)
    };
    let reach = pts[k].dist(pts[k + 1]);
    refine_across_near(a, b, p, d, hint)
        .filter(off_edge)
        .or_else(|| {
            roots_across_near(a, b, p, d, hint, reach)
                .into_iter()
                .filter(off_edge)
                .min_by(|x, y| x.dist(p).total_cmp(&y.dist(p)))
        })
        .or_else(|| refine_across_near(a, b, p, d, hint))
        .or_else(|| refine_on_contour(a, b, hint, Vec3::ZERO).map(|r| r.0))
        .unwrap_or(p)
}

/// The chord the arc length `s` falls in, and how far along it.
fn chord_at(pts: &[Point3], s: f64) -> (usize, f64) {
    let mut left = s.max(0.0);
    for (k, w) in pts.windows(2).enumerate() {
        let l = w[0].dist(w[1]);
        if left <= l || k + 2 == pts.len() {
            return (k, if l > 0.0 { (left / l).min(1.0) } else { 0.0 });
        }
        left -= l;
    }
    (0, 0.0)
}

/// The arc length along the branch where `p`, a point on both surfaces, lies on the curve it
/// follows, if it does: where the curve passes through the plane square to the nearest chord at
/// `p`'s foot on it, within the tolerance of `p`.
fn place_on(a: &Surface, b: &Surface, pts: &[Point3], p: Point3) -> Option<f64> {
    let on_both = |x: Point3| {
        let (ua, ub) = (a.project(x), b.project(x));
        a.eval(ua.x, ua.y).dist(x).max(b.eval(ub.x, ub.y).dist(x))
    };
    let mut s0 = 0.0;
    let mut best: Option<(f64, f64)> = None;
    let last = pts.len().saturating_sub(2);
    for (k, w) in pts.windows(2).enumerate() {
        let d = w[1] - w[0];
        let l2 = d.norm2();
        let l = l2.sqrt();
        if l2 > 0.0 {
            // At a joint of two chords the foot is the joint for every point in the wedge
            // between their end planes, which is on neither chord's own stretch.
            let t = (p - w[0]).dot(d) / l2;
            let t = t.clamp(
                if k > 0 { 0.0 } else { t.min(0.0) },
                if k < last { 1.0 } else { t.max(1.0) },
            );
            if (0.0..=1.0).contains(&t) {
                let foot = w[0] + d * t;
                let gap = p.dist(foot);
                // Where the surfaces meet at a tiny angle Newton's steps wander; the roots on the
                // line across the chord are bracketed and halved instead. Where they meet at an
                // angle `φ` the curve is settled only to the tolerance over `sin φ`, and where they
                // touch the line holds no root at all: a known point the way to which from the
                // nearest point of the branch keeps on both surfaces is that point.
                // A walk turns by no more than a tenth of a radian over a step, so its curve keeps
                // within a tenth of the chord's length of the chord: a point farther off than the
                // chord is long is on this stretch of it only in the band where the surfaces touch.
                if best.is_none_or(|x| gap < x.1)
                    && (gap <= l || gap * sine_at(a, b, foot) <= tol::LINEAR)
                    && refine_across(a, b, foot, d * (1.0 / l))
                        .into_iter()
                        .chain(roots_across(a, b, foot, d * (1.0 / l), l))
                        .chain([w[0], w[1]])
                        .min_by(|x, y| x.dist(p).total_cmp(&y.dist(p)))
                        .is_some_and(|q| {
                            q.dist(p) <= tol::LINEAR || in_band(sine_at(a, b, q), q, p, &on_both)
                        })
                {
                    best = Some((s0 + t * l, gap));
                }
            }
        }
        s0 += l;
    }
    if best.is_none() {
        for (k, q) in pts.iter().enumerate() {
            if q.dist(p) <= tol::LINEAR {
                return Some(arc(&pts[..=k]));
            }
        }
    }
    best.map(|b| b.0)
}

/// For `curve` over `range`, lying in `dom`'s surface: whether it runs inside the face anywhere,
/// and where it crosses the face's boundary. Between those places each stretch is inside or out
/// throughout.
fn in_surface(curve: &Curve, range: (f64, f64), dom: &Domain) -> (bool, Vec<f64>) {
    let mut at = Vec::new();
    for tr in dom.trims() {
        let Some(c) = &tr.curve else { continue };
        let r = (tr.t0.min(tr.t1), tr.t0.max(tr.t1));
        for p in csi::curve_curve(curve, range, c, r) {
            at.push(csi::curve_distance(curve, range, p).1);
        }
    }
    let mut ts = at.clone();
    ts.extend([range.0, range.1]);
    ts.sort_by(f64::total_cmp);
    let inside = ts.windows(2).any(|w| {
        w[1] - w[0] > 0.0
            && matches!(
                dom.locate(curve.eval(0.5 * (w[0] + w[1]))),
                Where::Inside(_)
            )
    });
    (inside, at)
}

/// The stretches of the curve where faces `a` and `b`, on one surface, meet where it passes
/// through itself, each between two of the seeds `vs` (a vertex and its parameters on each face's
/// sheet). Each point is told to a face by its parameters there, not by where it projects.
fn trace_sheet(
    faces: &[OutFace],
    doms: &[Domain],
    boxes: &[Aabb],
    pool: &[Point3],
    (a, b): (usize, usize),
    vs: &[(usize, Vec2, Vec2)],
    pinched: &[Pinched],
) -> Result<Vec<Stretch>> {
    let s = &faces[a].surface;
    let mut out: Vec<Stretch> = Vec::new();
    // From a pinch the curve runs, parameterized by how far apart its two parameters lie along
    // the line they leave on, to the first vertex of both faces on it.
    for &Pinched {
        v,
        w,
        k,
        near,
        step,
    } in pinched
    {
        // Within `near` both of the curve's parameters keep to a cusp about the kernel line that
        // no edge through the pinch enters (`pinch::reach`): the faces there are the curve's.
        let (p, q) = (w + step * (0.5 * near), w - step * (0.5 * near));
        let has = |f: usize, x: Vec2| doms[f].winding(x) != 0;
        if near > 0.0 && near.is_finite() && !((has(a, p) && has(b, q)) || (has(a, q) && has(b, p)))
        {
            continue;
        }
        let on = |sep: f64| {
            if sep == 0.0 {
                return Some((w, w));
            }
            double_point(s, k, w + k * (0.5 * sep), w - k * (0.5 * sep), sep)
        };
        let end = vs
            .iter()
            .filter_map(|&(x, ua, ub)| {
                let sep = (ua - ub).dot(k);
                let at = on(sep)?;
                (sep != 0.0 && s.eval(at.0.x, at.0.y).dist(pool[x]) <= tol::LINEAR)
                    .then_some((x, sep))
            })
            .min_by(|x, y| x.1.abs().total_cmp(&y.1.abs()));
        let Some((x, sep)) = end else {
            return Err(Error::Numerical(format!(
                "the curve where a swept sheet passes through itself from its pinch at \
                 ({:.6}, {:.6}, {:.6}) reaches no vertex",
                pool[v].x, pool[v].y, pool[v].z
            )));
        };
        let failed = std::cell::Cell::new(false);
        let at_f = |f: f64| match on(sep * f) {
            Some((ua, _)) => s.eval(ua.x, ua.y),
            None => {
                failed.set(true);
                pool[v]
            }
        };
        let size = pool[v].dist(pool[x]).max(tol::LINEAR);
        let (curve, range) =
            super::super::grazing::fit_exact(&at_f, (0.0, 1.0), (pool[v], pool[x]), size)?;
        if failed.get() {
            return Err(Error::Numerical(
                "a swept sheet's crossing with itself from its pinch could not be solved".into(),
            ));
        }
        let n = curve.breakpoints(range.0, range.1).len() + 2;
        // Along the curve its parameters move as the root of the distance from the pinch: the
        // samples halve toward it until the curve lies within the image's fit of the pinch.
        let mut fs: Vec<f64> = (0..=n).map(|i| i as f64 / n as f64).collect();
        let mut f = 1.0 / n as f64;
        while let Some((ua, _)) = on(sep * f * 0.5) {
            f *= 0.5;
            fs.push(f);
            if s.eval(ua.x, ua.y).dist(pool[v]) <= crate::topo::pcurve::SPLINE_FIT || f == 0.0 {
                break;
            }
        }
        fs.sort_by(f64::total_cmp);
        let samples: Vec<(Point3, Vec2, Vec2)> = fs
            .into_iter()
            .filter_map(|f| {
                let (ua, ub) = on(sep * f)?;
                Some((s.eval(ua.x, ua.y), ua, ub))
            })
            .collect();
        out.push(Stretch {
            faces: (a, b),
            curve: Rc::new(curve),
            range,
            ends: (v, x),
            sheets: Some(Rc::new(samples)),
        });
    }
    let region = padded(&meet(&boxes[a], &boxes[b]), tol::LINEAR);
    // A pinch is a point of the curve with one parameter on both sheets: no walk starts there.
    let seed_pts: Vec<(Point3, Option<(Vec2, Vec2)>)> = vs
        .iter()
        .filter(|h| h.1 != h.2)
        .map(|&(v, ua, ub)| (pool[v], Some((ua, ub))))
        .collect();
    let known: Vec<Point3> = vs.iter().map(|h| pool[h.0]).collect();
    let (branches, _) = march::walk_seeded(&Ctx::NONE, s, s, &region, &seed_pts, &known, true)?;
    let held = |f: usize, uv: Vec2| doms[f].inside_image(uv).is_some();
    for br in branches {
        let pts = &br.points;
        if pts.len() < 2 {
            continue;
        }
        let lens: Vec<f64> = std::iter::once(0.0)
            .chain(pts.windows(2).scan(0.0, |acc, w| {
                *acc += w[0].dist(w[1]);
                Some(*acc)
            }))
            .collect();
        // The branch's own parameters at arc length `x`, between its points'.
        let hint = |x: f64| -> (Point3, Vec2, Vec2) {
            let k = lens.partition_point(|&l| l < x).clamp(1, pts.len() - 1);
            let span = lens[k] - lens[k - 1];
            let f = if span > 0.0 {
                ((x - lens[k - 1]) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (
                pts[k - 1].lerp(pts[k], f),
                br.uvs[k - 1].0.lerp(br.uvs[k].0, f),
                br.uvs[k - 1].1.lerp(br.uvs[k].1, f),
            )
        };
        // How far apart two parameters lie on the sheet, to first order.
        let apart = |x: Vec2, y: Vec2| {
            let (_, su, sv) = s.d1(x.x, x.y);
            (su * (y.x - x.x) + sv * (y.y - x.y)).norm()
        };
        // The point at arc length `x`, refined onto both sheets from the branch's parameters:
        // a refinement that leaves either sheet for the other's place is not the branch's.
        let exact = |x: f64| -> (Point3, Vec2, Vec2) {
            let (p, ha, hb) = hint(x);
            let reach = step_after(pts, x).max(tol::LINEAR);
            match refine_onto_both_near(s, s, p, Some((ha, hb))) {
                Some((q, uv)) if apart(ha, uv.0) <= reach && apart(hb, uv.1) <= reach => {
                    (q, uv.0, uv.1)
                }
                _ => (p, ha, hb),
            }
        };
        // Each seed on the branch: where, and its parameters on the branch's first sheet and its
        // second. Where both faces are one, either of the seed's is the first: the nearer.
        let mut at: Vec<(f64, usize, Vec2, Vec2)> = Vec::new();
        for &(v, ua, ub) in vs {
            let p = pool[v];
            let k = (0..pts.len() - 1)
                .min_by(|&i, &j| {
                    seg_dist(p, pts[i], pts[i + 1]).total_cmp(&seg_dist(p, pts[j], pts[j + 1]))
                })
                .unwrap_or(0);
            let d = pts[k + 1] - pts[k];
            let l2 = d.norm2();
            let f = if l2 > 0.0 {
                ((p - pts[k]).dot(d) / l2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let x = lens[k] + f * (lens[k + 1] - lens[k]);
            // Where the sheets cross at a small angle the seed, solved on an edge's fitted
            // curve, lies along the crossing from the branch's own point there by the fit over
            // the angle's sine: it is on the branch within the tolerance's band ([`in_band`]).
            let (q, qa, qb) = exact(x);
            let on_both = |y: Point3| {
                let (wa, wb) = (s.project_near(y, qa), s.project_near(y, qb));
                s.eval(wa.x, wa.y).dist(y).max(s.eval(wb.x, wb.y).dist(y))
            };
            let sine = s.normal(qa.x, qa.y).cross(s.normal(qb.x, qb.y)).norm();
            if q.dist(p) <= tol::LINEAR || in_band(sine, q, p, &on_both) {
                let (_, ha, hb) = hint(x);
                let near = |w: Vec2, h: Vec2| match s.v_period() {
                    Some(per) => Vec2::new(w.x, w.y + per * ((h.y - w.y) / per).round()),
                    None => w,
                };
                let straight = apart(ha, near(ua, ha)) + apart(hb, near(ub, hb));
                let turned = apart(ha, near(ub, ha)) + apart(hb, near(ua, hb));
                let (ua, ub) = if a == b && turned < straight {
                    (ub, ua)
                } else {
                    (ua, ub)
                };
                at.push((x, v, near(ua, ha), near(ub, hb)));
            }
        }
        at.sort_by(|x, y| x.0.total_cmp(&y.0));
        at.dedup_by(|x, y| x.1 == y.1);
        for w in at.windows(2) {
            let ((x0, v0, ua0, ub0), (x1, v1, ua1, ub1)) = (w[0], w[1]);
            let (_, ma, mb) = exact(0.5 * (x0 + x1));
            if v0 == v1 || !(held(a, ma) && held(b, mb)) {
                continue;
            }
            // Its ends are the seeds, at the parameters they were solved at.
            let n = pts.len().max(2);
            let samples: Vec<(Point3, Vec2, Vec2)> = (0..=n)
                .map(|k| match k {
                    0 => (pool[v0], ua0, ub0),
                    k if k == n => (pool[v1], ua1, ub1),
                    k => exact(x0 + (x1 - x0) * k as f64 / n as f64),
                })
                .collect();
            let at_f = |f: f64| exact(x0 + (x1 - x0) * f).0;
            let size = pool[v0].dist(pool[v1]).max(tol::LINEAR);
            let (curve, range) =
                super::super::grazing::fit_exact(&at_f, (0.0, 1.0), (pool[v0], pool[v1]), size)?;
            out.push(Stretch {
                faces: (a, b),
                curve: Rc::new(curve),
                range,
                ends: (v0, v1),
                sheets: Some(Rc::new(samples)),
            });
        }
    }
    Ok(out)
}

fn seg_dist(p: Point3, a: Point3, b: Point3) -> f64 {
    let d = b - a;
    let l2 = d.norm2();
    let t = if l2 > 0.0 {
        ((p - a).dot(d) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.dist(a + d * t)
}

/// The direction of `s`'s parameters at `w` along which it does not move to first order: the
/// lesser singular vector of its derivative, at a pinch the line along which its two sheets leave.
fn kernel(s: &Surface, w: Vec2) -> Vec2 {
    let (_, su, sv) = s.d1(w.x, w.y);
    let (a, b, c) = (su.dot(su), su.dot(sv), sv.dot(sv));
    let least = 0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt();
    let k = if (a - least).abs() >= (c - least).abs() {
        Vec2::new(-b, a - least)
    } else {
        Vec2::new(c - least, -b)
    };
    k * (1.0 / k.norm())
}

/// Two parameters of `s` with one point, `sep` apart along `k` (Newton on `S(a) = S(b)`).
fn double_point(s: &Surface, k: Vec2, a: Vec2, b: Vec2, sep: f64) -> Option<(Vec2, Vec2)> {
    let (mut a, mut b) = (a, b);
    for _ in 0..50 {
        let (pa, ua, va) = s.d1(a.x, a.y);
        let (pb, ub, vb) = s.d1(b.x, b.y);
        let r = pa - pb;
        let rows = [
            [ua.x, va.x, -ub.x, -vb.x, -r.x],
            [ua.y, va.y, -ub.y, -vb.y, -r.y],
            [ua.z, va.z, -ub.z, -vb.z, -r.z],
            [k.x, k.y, -k.x, -k.y, -((a - b).dot(k) - sep)],
        ];
        let d = solve4(rows)?;
        a = a + Vec2::new(d[0], d[1]);
        b = b + Vec2::new(d[2], d[3]);
        if d.iter().all(|x| x.abs() <= 1e-15)
            || r.norm() <= 1e-2 * tol::LINEAR && d.iter().all(|x| x.abs() <= 1e-12)
        {
            return Some((a, b));
        }
    }
    let r = s.eval(a.x, a.y).dist(s.eval(b.x, b.y));
    (r <= 1e-2 * tol::LINEAR).then_some((a, b))
}

fn solve4(mut m: [[f64; 5]; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let piv = (c..4).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[piv][c].abs() <= f64::MIN_POSITIVE {
            return None;
        }
        m.swap(c, piv);
        for r in 0..4 {
            if r != c {
                let f = m[r][c] / m[c][c];
                let pivot = m[c];
                for (x, p) in m[r].iter_mut().zip(pivot).skip(c) {
                    *x -= f * p;
                }
            }
        }
    }
    Some([
        m[0][4] / m[0][0],
        m[1][4] / m[1][1],
        m[2][4] / m[2][2],
        m[3][4] / m[3][3],
    ])
}

/// A bound on a polynomial spline's second derivative in the plane: its second derivative's
/// B-spline control points, the steps of the first's over their knot spans (de Boor), hold it.
fn bend(s: &crate::geom::BSpline) -> f64 {
    let (p, t, c) = (s.degree(), s.knots(), s.control_points());
    if p < 2 || c.len() < 3 {
        return 0.0;
    }
    let step = |a: Vec2, b: Vec2, k: f64, den: f64| {
        if den > 0.0 {
            (b - a) * (k / den)
        } else {
            Vec2::new(0.0, 0.0)
        }
    };
    let q: Vec<Vec2> = (0..c.len() - 1)
        .map(|i| {
            let (a, b) = (Vec2::new(c[i].x, c[i].y), Vec2::new(c[i + 1].x, c[i + 1].y));
            step(a, b, p as f64, t[i + p + 1] - t[i + 1])
        })
        .collect();
    (0..q.len() - 1)
        .map(|i| step(q[i], q[i + 1], (p - 1) as f64, t[i + p + 1] - t[i + 2]).norm())
        .fold(0.0, f64::max)
}

/// The faces fitted at an edge's plane of (τ, edge parameter), and the grazing pieces' curves in
/// those planes: on such a face a piece's parameters are known exactly, not by projection.
pub(in crate::sweep::solid) struct Images {
    /// For each face, the edge whose plane its surface is fitted at.
    pub planes: Vec<Option<usize>>,
    /// Each grazing piece's edge, its curve in that edge's plane, and how far the piece's own
    /// parameters there may lie from that curve: one for each edge's plane the piece has a curve
    /// in, as a piece two spans of a motion share has in a plane of each.
    pub curves: HashMap<usize, Vec<ImageCurve>>,
}

/// A pinch two faces share: its vertex, its parameter, the unit kernel there, the least room any
/// edge through it leaves (in [`pinch::Disc`]'s units), and the step along the kernel that is one
/// of those units.
#[derive(Clone, Copy)]
struct Pinched {
    v: usize,
    w: Vec2,
    k: Vec2,
    near: f64,
    step: Vec2,
}

/// A piece's curve in its face's parameters: a line exactly, or a curve within its tolerance.
enum Image {
    Line(Vec2, Vec2),
    Curve(std::sync::Arc<Curve>, (f64, f64), f64),
}

impl Images {
    fn of(&self, face: usize, tr: &Trim) -> Option<Image> {
        // A face fitted at no edge's plane still has its own boundary's spline in its parameters.
        let Some(e) = self.planes.get(face).copied().flatten() else {
            let UvMap::Spline(sp) = &tr.map else {
                return None;
            };
            let range = (tr.t0.min(tr.t1), tr.t0.max(tr.t1));
            return Some(Image::Curve(
                std::sync::Arc::new(Curve::BSpline((**sp).clone())),
                range,
                FIT,
            ));
        };
        if let UvMap::Affine { origin, dir } = tr.map {
            return Some(Image::Line(origin + dir * tr.t0, origin + dir * tr.t1));
        }
        let (_, curve, range, pad) = self.curves.get(&tr.piece)?.iter().find(|im| im.0 == e)?;
        Some(Image::Curve(
            std::sync::Arc::new((**curve).clone()),
            *range,
            *pad,
        ))
    }
}

impl Image {
    /// The curve as one of points `(u, v, 0)`, and its range.
    fn curve(&self) -> Option<(Curve, (f64, f64))> {
        match self {
            Image::Line(a, b) => {
                let (line, len) = crate::geom::Line::through(
                    Point3::new(a.x, a.y, 0.0),
                    Point3::new(b.x, b.y, 0.0),
                )?;
                Some((Curve::Line(line), (0.0, len)))
            }
            Image::Curve(c, range, _) => Some(((**c).clone(), *range)),
        }
    }

    /// The curve as an edge leaving its end nearer `near`, for [`pinch::reach`].
    fn edge(&self, near: Vec2) -> Option<pinch::Edge> {
        match self {
            Image::Line(a, b) => {
                let (end, other) = if (*a - near).norm() <= (*b - near).norm() {
                    (*a, *b)
                } else {
                    (*b, *a)
                };
                Some(pinch::Edge {
                    end,
                    tangent: other - end,
                    bend: 0.0,
                    clear: f64::INFINITY,
                })
            }
            Image::Curve(c, (r0, r1), _) => {
                let flat = |p: Point3| Vec2::new(p.x, p.y);
                let (t, toward) =
                    if (flat(c.eval(*r0)) - near).norm() <= (flat(c.eval(*r1)) - near).norm() {
                        (*r0, *r1)
                    } else {
                        (*r1, *r0)
                    };
                let end = flat(c.eval(t));
                let d = c.d1(t).1;
                let tangent = Vec2::new(d.x, d.y);
                let bend = match &**c {
                    Curve::Line(_) => 0.0,
                    Curve::BSpline(s) if !s.is_periodic() => bend(s),
                    _ => return None,
                };
                // Past `reach` along its parameter the curve may turn back toward its end: it is
                // kept out by its control box there.
                let reach = tangent.norm() / bend;
                let clear = if reach >= (toward - t).abs() {
                    f64::INFINITY
                } else {
                    let from = t + reach * (toward - t).signum();
                    let bb = c.bbox(from.min(toward), from.max(toward));
                    let dx = (bb.min.x - end.x).max(end.x - bb.max.x).max(0.0);
                    let dy = (bb.min.y - end.y).max(end.y - bb.max.y).max(0.0);
                    dx.hypot(dy)
                };
                Some(pinch::Edge {
                    end,
                    tangent,
                    bend,
                    clear,
                })
            }
        }
    }

    /// How far the piece's own parameters may lie from the curve.
    fn pad(&self) -> f64 {
        match self {
            Image::Line(..) => FIT,
            Image::Curve(.., pad) => *pad,
        }
    }

    /// Whether the curve passes within its tolerance of the box `(lo, hi)`: its stretches' boxes,
    /// split until one meeting the box is no bigger than it.
    fn meets(&self, lo: Vec2, hi: Vec2) -> bool {
        let pad = self.pad();
        let target = Aabb {
            min: Point3::new(lo.x - pad, lo.y - pad, 0.0),
            max: Point3::new(hi.x + pad, hi.y + pad, 0.0),
        };
        let size = (hi - lo).norm();
        let flat = |q: Vec2| Point3::new(q.x, q.y, 0.0);
        let bbox = |t0: f64, t1: f64| match self {
            Image::Line(a, b) => {
                let (p, q) = (flat(a.lerp(*b, t0)), flat(a.lerp(*b, t1)));
                Aabb {
                    min: Point3::new(p.x.min(q.x), p.y.min(q.y), 0.0),
                    max: Point3::new(p.x.max(q.x), p.y.max(q.y), 0.0),
                }
            }
            Image::Curve(c, (r0, r1), _) => {
                let at = |f: f64| r0 + (r1 - r0) * f;
                let mut b = c.bbox(at(t0), at(t1));
                b.min.z = 0.0;
                b.max.z = 0.0;
                b
            }
        };
        let mut stack = vec![(0.0, 1.0)];
        while let Some((t0, t1)) = stack.pop() {
            let b = bbox(t0, t1);
            if !overlap(&b, &target) {
                continue;
            }
            let mid = 0.5 * (t0 + t1);
            if b.diagonal() <= size || mid <= t0 || mid >= t1 {
                return true;
            }
            stack.push((t0, mid));
            stack.push((mid, t1));
        }
        false
    }
}

/// The curves where a face on a sheet that pinches at a vertex crosses a face on another surface
/// through that vertex, from the pinch. No piece of either face's boundary passes through the
/// other there, so no seed of Step 1 finds them: the curve leaves the pinch, a corner of both,
/// into both, and may next meet their boundaries only at another vertex they share.
///
/// In the sheet's parameters the curve is the zero set of `f(x) = n·(S(x) − S(w))`, for `w` the
/// pinch and `n` the other surface's normal there. Where `n` lies across the line the sheet's
/// derivative maps onto at the pinch, `f`'s gradient `n·S'(w)` vanishes with it, and where `f`'s
/// Hessian `n·S''(w)` is indefinite `w` is a saddle of `f`: its zero set is two curves crossing
/// there, leaving along the Hessian's null directions (Morse's lemma; Patrikalakis and Maekawa,
/// "Shape Interrogation for Computer Aided Design and Manufacturing", 2002, §5.8.2, find an
/// intersection curve's branches at a point where its gradient vanishes the same way). Elsewhere
/// it leaves across the gradient. Each way that enters both faces is followed by its distance
/// along that way, solved on both surfaces at once, to a vertex both faces share.
fn pinch_crossings(
    faces: &[OutFace],
    doms: &[Domain],
    pool: &[Point3],
    pinches: &[usize],
    found: &[Stretch],
) -> Result<Vec<Stretch>> {
    let mut out: Vec<Stretch> = Vec::new();
    let corner = |f: usize, v: usize| faces[f].loops.iter().flatten().any(|t| t.v0 == v);
    for &v in pinches {
        for i in 0..faces.len() {
            let Surface::Nurbs(n) = &faces[i].surface else {
                continue;
            };
            if !corner(i, v) {
                continue;
            }
            let Some(w) = pinch::solve(n, doms[i].own_uv(pool[v])) else {
                continue;
            };
            if n.eval(w.x, w.y).dist(pool[v]) > tol::LINEAR {
                continue;
            }
            let si = &faces[i].surface;
            // The face's size in its parameters, which the first step from the pinch is a
            // share of.
            let span = (doms[i].hi - doms[i].lo).norm();
            for j in 0..faces.len() {
                if j == i || faces[j].surface == faces[i].surface || !corner(j, v) {
                    continue;
                }
                // A curve already found through the vertex: by the steps before, or from the
                // vertex at its other end.
                if found.iter().chain(&out).any(|st| {
                    (st.ends.0 == v || st.ends.1 == v) && (st.faces == (i, j) || st.faces == (j, i))
                }) {
                    continue;
                }
                let sj = &faces[j].surface;
                let wj = doms[j].own_uv(pool[v]);
                let nj = sj.normal(wj.x, wj.y);
                let (_, su, sv) = si.d1(w.x, w.y);
                let [_, _, _, suu, suv, svv] = n.d2(w.x, w.y);
                let g = Vec2::new(nj.dot(su), nj.dot(sv));
                let (a, b, c) = (nj.dot(suu), nj.dot(suv), nj.dot(svv));
                let h0 = 1e-6 * span;
                let hess = a.abs().max(b.abs()).max(c.abs());
                let ways: Vec<Vec2> = if g.norm() <= hess * h0 {
                    let disc = b * b - a * c;
                    if disc <= 0.0 {
                        continue;
                    }
                    let r = disc.sqrt();
                    let raw = if a.abs() >= c.abs() {
                        [Vec2::new(-b + r, a), Vec2::new(-b - r, a)]
                    } else {
                        [Vec2::new(c, -b + r), Vec2::new(c, -b - r)]
                    };
                    raw.iter()
                        .filter_map(|d| {
                            let l = d.norm();
                            (l > 0.0).then(|| *d * (1.0 / l))
                        })
                        .flat_map(|d| [d, -d])
                        .collect()
                } else {
                    let d = Vec2::new(-g.y, g.x) * (1.0 / g.norm());
                    vec![d, -d]
                };
                for d in ways {
                    if doms[i].winding(w + d * h0) == 0 || doms[i].winding(w + d * (10.0 * h0)) == 0
                    {
                        continue;
                    }
                    let Some(st) = follow(faces, doms, pool, (i, j), v, w, d, h0)? else {
                        continue;
                    };
                    out.push(st);
                }
            }
        }
    }
    Ok(out)
}

/// The point where `si` at `x` meets `sj` at `y` with `(x − w)·d = s`, by Newton's method on both
/// at once from `(x, y)`.
fn meet_along(
    si: &Surface,
    sj: &Surface,
    (w, d, s): (Vec2, Vec2, f64),
    (mut x, mut y): (Vec2, Vec2),
) -> Option<(Vec2, Vec2)> {
    for _ in 0..50 {
        let (pa, ua, va) = si.d1(x.x, x.y);
        let (pb, ub, vb) = sj.d1(y.x, y.y);
        let r = pa - pb;
        let rows = [
            [ua.x, va.x, -ub.x, -vb.x, -r.x],
            [ua.y, va.y, -ub.y, -vb.y, -r.y],
            [ua.z, va.z, -ub.z, -vb.z, -r.z],
            [d.x, d.y, 0.0, 0.0, -((x - w).dot(d) - s)],
        ];
        let step = solve4(rows)?;
        x = x + Vec2::new(step[0], step[1]);
        y = y + Vec2::new(step[2], step[3]);
        if step.iter().all(|z| z.abs() <= 1e-15) {
            break;
        }
    }
    let gap = si.eval(x.x, x.y).dist(sj.eval(y.x, y.y));
    (gap <= 1e-3 * tol::LINEAR).then_some((x, y))
}

/// The curve where faces `i` (on a sheet pinched at vertex `v`, parameter `w`) and `j` cross,
/// followed from the pinch the way `d` in `i`'s parameters, by its distance along `d`, to the
/// first vertex both faces share: the stretch between, or `None` where the way leaves either face
/// first, or turns back along `d` before a vertex.
#[allow(clippy::too_many_arguments)]
fn follow(
    faces: &[OutFace],
    doms: &[Domain],
    pool: &[Point3],
    (i, j): (usize, usize),
    v: usize,
    w: Vec2,
    d: Vec2,
    h0: f64,
) -> Result<Option<Stretch>> {
    let (si, sj) = (&faces[i].surface, &faces[j].surface);
    let corner = |f: usize, x: usize| faces[f].loops.iter().flatten().any(|t| t.v0 == x);
    let ends: Vec<usize> = faces[i]
        .loops
        .iter()
        .flatten()
        .map(|t| t.v0)
        .filter(|&x| x != v && corner(j, x))
        .collect();
    let first = w + d * h0;
    let Some(mut at) = meet_along(
        si,
        sj,
        (w, d, h0),
        (first, sj.project(si.eval(first.x, first.y))),
    ) else {
        return Ok(None);
    };
    // Continued in steps along `d`, each from the last two, halved where Newton's method does
    // not settle near the step's guess.
    let mut table: Vec<(f64, Vec2, Vec2)> =
        vec![(0.0, w, doms[j].own_uv(pool[v])), (h0, at.0, at.1)];
    let span = (doms[i].hi - doms[i].lo).norm();
    let mut ds = h0;
    let mut s = h0;
    let end = loop {
        if table.len() > 100_000 || ds <= 1e-3 * h0 {
            return Ok(None);
        }
        let n = table.len();
        let (s0, x0, y0) = table[n - 2];
        let (s1, x1, y1) = table[n - 1];
        let f = ds / (s1 - s0);
        let guess = (x1 + (x1 - x0) * f, y1 + (y1 - y0) * f);
        let Some(next) = meet_along(si, sj, (w, d, s + ds), guess) else {
            ds *= 0.5;
            continue;
        };
        let moved = (next.0 - guess.0).norm();
        if moved > 0.1 * ds.max((x1 - x0).norm()) {
            ds *= 0.5;
            continue;
        }
        // Out of a face, off its boundary: leaving the pinch the curve runs within the tolerance
        // of the faces' edges through it, which it leaves tangent to, and there is in both.
        let p = si.eval(next.0.x, next.0.y);
        let out = |f: usize, uv: Vec2| doms[f].winding(uv) == 0 && !doms[f].on_boundary(p);
        if out(i, next.0) || out(j, next.1) {
            // Out of a face: through its boundary at a vertex both share, or not this way.
            let near = ends.iter().copied().find(|&x| {
                let q = pool[x];
                q.dist(p) <= 4.0 * si.eval(x1.x, x1.y).dist(p).max(tol::LINEAR)
            });
            match near {
                Some(x) => break x,
                None => return Ok(None),
            }
        }
        s += ds;
        at = next;
        table.push((s, at.0, at.1));
        ds = (1.5 * ds).min(1e-2 * span);
    };
    // The vertex's own parameters along `d`.
    let wx = match si {
        Surface::Nurbs(n) => {
            pinch::solve(n, doms[i].own_uv(pool[end])).unwrap_or(doms[i].own_uv(pool[end]))
        }
        _ => doms[i].own_uv(pool[end]),
    };
    let s_end = (wx - w).dot(d);
    if s_end <= s {
        return Ok(None);
    }
    let near = |t: f64| {
        let k = table.partition_point(|e| e.0 < t).clamp(1, table.len() - 1);
        let (a, b) = (table[k - 1], table[k]);
        let f = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
        (a.1.lerp(b.1, f), a.2.lerp(b.2, f))
    };
    let point = |t: f64| -> Option<(Vec2, Vec2)> {
        if t <= 0.0 {
            return Some((w, doms[j].own_uv(pool[v])));
        }
        if t >= s_end {
            return Some((wx, doms[j].own_uv(pool[end])));
        }
        meet_along(si, sj, (w, d, t), near(t))
    };
    // A curve along an edge of either face, as one both lie on, is that edge: no crossing.
    let Some((mx, _)) = point(0.5 * s_end) else {
        return Ok(None);
    };
    let mid = si.eval(mx.x, mx.y);
    if doms[i].on_boundary(mid) || doms[j].on_boundary(mid) {
        return Ok(None);
    }
    let failed = std::cell::Cell::new(false);
    let at_f = |f: f64| match point(s_end * f) {
        Some((x, _)) if f > 0.0 && f < 1.0 => si.eval(x.x, x.y),
        Some(_) if f <= 0.0 => pool[v],
        Some(_) => pool[end],
        None => {
            failed.set(true);
            pool[v]
        }
    };
    let size = pool[v].dist(pool[end]).max(tol::LINEAR);
    let (curve, range) =
        super::super::grazing::fit_exact(&at_f, (0.0, 1.0), (pool[v], pool[end]), size)?;
    if failed.get() {
        return Err(Error::Numerical(
            "a crossing from a swept sheet's pinch could not be solved along its way".into(),
        ));
    }
    let n = curve.breakpoints(range.0, range.1).len() + 2;
    let mut fs: Vec<f64> = (0..=4 * n).map(|k| k as f64 / (4 * n) as f64).collect();
    // Near the pinch the parameters move as the root of the distance: samples halve toward it.
    let mut f = 1.0 / (4 * n) as f64;
    while f * s_end > h0 {
        f *= 0.5;
        fs.push(f);
    }
    fs.sort_by(f64::total_cmp);
    let samples: Vec<(Point3, Vec2, Vec2)> = fs
        .into_iter()
        .filter_map(|f| {
            let (x, y) = point(s_end * f)?;
            Some((si.eval(x.x, x.y), x, y))
        })
        .collect();
    Ok(Some(Stretch {
        faces: (i, j),
        curve: Rc::new(curve),
        range,
        ends: (v, end),
        sheets: Some(Rc::new(samples)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Line;

    fn raw(a: Point3, b: Point3, ends: (usize, usize)) -> Raw {
        let (line, len) = Line::through(a, b).unwrap();
        Raw {
            curve: Curve::Line(line),
            range: (0.0, len),
            ends,
            sheets: Vec::new(),
        }
    }

    // A trace names the vertices it adds after the pool's, as the pool stood when it ran. By
    // the time what it found is taken up the pool may hold more, from the traces taken up
    // before it: its own are given their places then, one that lies on a vertex already there
    // becomes that vertex, and a stretch whose two ends are then one vertex is dropped.
    #[test]
    fn a_trace_s_vertices_are_placed_in_a_pool_that_has_grown_since_it_ran() {
        let at = |x: f64| Point3::new(x, 0.0, 0.0);
        // The pool held two vertices when the trace ran, and a third has been added since.
        let mut pool = vec![at(0.0), at(1.0), at(5.0)];
        let base = 2;
        // The trace's own: one new place, one on the vertex added since, one on a vertex the
        // pool held all along, each within the tolerance.
        let extra = vec![
            at(2.0),
            at(5.0 + 0.5 * tol::LINEAR),
            at(1.0 - 0.5 * tol::LINEAR),
        ];
        let raws = vec![
            raw(at(0.0), at(2.0), (0, base)),
            raw(at(2.0), at(5.0), (base, base + 1)),
            raw(at(1.0), at(1.0 + 1e-3), (1, base + 2)),
        ];
        let stretches = take_up(&mut pool, base, (3, 7), (extra, raws));
        // One vertex is new, after the three.
        assert_eq!(pool.len(), 4);
        assert_eq!(pool[3], at(2.0));
        // The third stretch ran from vertex 1 to a place that is vertex 1.
        let ends: Vec<(usize, usize)> = stretches.iter().map(|s| s.ends).collect();
        assert_eq!(ends, vec![(0, 3), (3, 2)]);
        assert!(stretches.iter().all(|s| s.faces == (3, 7)));
    }
}
