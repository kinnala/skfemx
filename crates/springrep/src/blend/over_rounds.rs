//! A rolled fillet along a concave tangent chain that runs over a round made earlier across the
//! convex edge between one of the chain's faces and that round's own wall: the round of a bar's
//! crown to the hub that stands out of it, made after the hub's round to the flat cut across the
//! crown a little below its highest line.
//!
//! Had the two been made together they would cross past that edge as the runs of a chain that
//! turns a sharp corner do ([`super::rolled_cross`]): what each adds kept on the near side of the
//! other's wall, and past it where the other's round takes it in too. The earlier round was cut so
//! when it was made, by the chain's face; and where the chain's face rises over the earlier
//! round's wall, as the crown does over the flat, that cut ran along the whole of the earlier
//! round, which lost its top where the crown stands over it. So the chain's piece, rolled as a
//! solid of its own run on past its ends ([`rolling::solid`]), keeps what lies on the material's
//! side of the earlier round's wall or inside that round, made again whole from its torus, its
//! wall and the cylinder on its axis it rolls against: on the chain's side of the edge that is
//! the crossing, and on the wall's the top the earlier round lost, put back.
//!
//! Two kinds of round are made again. One turned about its axis: a torus between a plane square
//! to the axis and the cylinder on it, as the hub's round to the flat. And one that runs along
//! its axis: a cylinder between a plane along the axis and a cylinder whose axis runs beside its
//! own, as the hub's round to a wall the crown falls to. The second's contact on the hub is a
//! line the chain's own contact comes to, and there the chain's round, the earlier round and the
//! hub all share one tangent plane: the crease between the two rounds starts at that point with
//! no angle between them. A trace of the crease across the chain's fitted round comes to the point
//! only to about a micron. The crease is found instead from the roll's own sections, starting at
//! the point exactly ([`rolling::tool::Rolled::meets`]), and handed to the booleans that cut the
//! piece by the earlier round and join it to the body, which take it whole.
//!
//! A chain that runs over rounds of both kinds, as the crown's does where the hub was rounded to
//! the walls and to the flat before it, is refused still: what the first kind's piece keeps of
//! the second's does not come out of the booleans.

use std::collections::BTreeSet;
use std::f64::consts::{PI, TAU};

use super::{
    Clip, Kind, Picked, Rims, clipped, cuts_along, faces_at, leaving, outward, rolling,
    rolling::tool::Crease, run, shared_edges,
};
use crate::{
    Error, Result, boolean, check,
    ctx::Ctx,
    geom::{BSpline, Cylinder, Surface, Torus},
    math::{Aabb, Frame, Point3, Vec2},
    profile::{NamedSegment, Profile},
    sweep, tol,
    topo::{Brep, FaceId, FaceName, VertexId},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "a rolling-ball fillet over a round made earlier, {why}"
    )))
}

/// A round made earlier that the chain runs over: its face, a torus or a cylinder, its own wall
/// (a plane square to a torus's axis, or along a cylinder's), and the chain's side it lies against
/// (a cylinder on a torus's axis, or one whose axis runs beside a cylinder's own).
struct Earlier {
    face: FaceId,
    wall: FaceId,
    side: usize,
}

/// The fillet of `radius` along those of the picked edges `groups` that are each an open concave
/// tangent chain running over rounds made earlier ([`Earlier`]), the rest left as they lie; none
/// where no group is such a chain. Every chain's piece is made from `body` before any is joined
/// to it: the booleans that join one can leave the body with local tolerances, on which no ball
/// is rolled.
pub(super) fn blend(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    groups: &[Vec<usize>],
    radius: f64,
    rim: Rims,
    feature: &str,
) -> Result<Option<Brep>> {
    let mut pieces = Vec::with_capacity(groups.len());
    for group in groups {
        if let Some(p) = piece(ctx, body, picked, group, radius, rim, feature)? {
            pieces.push(p);
        }
    }
    if pieces.is_empty() {
        return Ok(None);
    }
    // Faces of a piece that are no part of the blend or of a round made again lie inside the
    // body, which takes them in.
    let mut out = body.clone();
    for (p, creases) in pieces {
        ctx.poll()?;
        // The rounds made earlier meet the piece's rolled faces along the creases it was cut
        // along: the same meeting again, given whole.
        let known = boolean::Known {
            facts: shared_edges(&out, &p),
            cuts: cuts_along(&out, &p, &creases),
            ..Default::default()
        };
        out = boolean::boolean_known(ctx, &out, &p, boolean::Op::Union, &known)
            .map_err(|x| failed("the piece joined to the body", x))?;
    }
    let problems = check::check(&out);
    if !problems.is_empty() {
        return unsupported(&format!("whose result does not check: {}", problems[0]));
    }
    Ok(Some(out))
}

/// The piece of the fillet of `radius` along the picked edges `group`, an open concave tangent
/// chain, where it runs over rounds made earlier, with the creases along which its rolled faces
/// meet those of the rounds that are cylinders, found from the roll's own sections; none where it
/// runs over none, or the chain is not such a one.
fn piece(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    group: &[usize],
    radius: f64,
    rim: Rims,
    feature: &str,
) -> Result<Option<(Brep, Vec<Crease>)>> {
    // An open chain, every edge concave, running straight on through each inner vertex.
    let mut uses: std::collections::BTreeMap<VertexId, Vec<usize>> = Default::default();
    for &i in group {
        let e = body.edge(picked[i].edge);
        if e.start == e.end || e.curve.is_none() {
            return Ok(None);
        }
        uses.entry(e.start).or_default().push(i);
        uses.entry(e.end).or_default().push(i);
    }
    let mut ends: Vec<(VertexId, usize)> = Vec::new();
    for (&v, at) in &uses {
        match at[..] {
            [i] => ends.push((v, i)),
            [i, j] => {
                let (Some(a), Some(b)) = (
                    leaving(body, picked[i].edge, v),
                    leaving(body, picked[j].edge, v),
                ) else {
                    return Ok(None);
                };
                if (a + b).norm() > 0.1 {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }
    }
    if ends.len() != 2
        || group
            .iter()
            .any(|&i| run::convex(body, picked[i].coedges[0]) != Some(false))
    {
        return Ok(None);
    }
    let sides: [BTreeSet<FaceId>; 2] =
        std::array::from_fn(|k| group.iter().map(|&i| picked[i].faces[k]).collect());
    let chain_faces: BTreeSet<FaceId> = sides.iter().flatten().copied().collect();
    let found = earlier_rounds(body, &sides, &ends);
    if found.is_empty() {
        return Ok(None);
    }

    // The chain's piece, rolled as a solid run on past both ends.
    let chain: Vec<Picked> = group.iter().map(|&i| picked[i].clone()).collect();
    let names: Vec<BTreeSet<FaceName>> = chain
        .iter()
        .map(|pk| {
            pk.pairs
                .iter()
                .map(|&p| Kind::Fillet { radius }.face_name(feature, p))
                .collect()
        })
        .collect();
    let one_plane = |k: usize| {
        let f = chain[0].faces[k];
        chain.iter().all(|pk| pk.faces[k] == f) && matches!(body.face(f).surface, Surface::Plane(_))
    };
    let keep = (0..2).find(|&k| one_plane(k));
    let lift = 0.1 * radius;
    let rounds: Vec<Cylinder> = found
        .iter()
        .filter_map(|e| match &body.face(e.face).surface {
            Surface::Cylinder(c) => Some(c.clone()),
            _ => None,
        })
        .collect();
    let spec = rolling::tool::Spec {
        run: 4.0 * radius,
        run_at: Vec::new(),
        keep,
        lift,
        // Cut at each tangent vertex of the chain: run on through them as one face, its contacts
        // lie off the faces they touch by more than the booleans take as on them.
        join: false,
        own_past: false,
        // Where the rolled surface meets each round made earlier that is a cylinder: the crease
        // between the two starts where the round, the face it stands beside and the rolled
        // surface share one tangent plane, which no trace across the fitted surface comes to.
        against: rounds.clone(),
        found: Some(rolling::tool::Found {
            ends: true,
            curves: Default::default(),
        }),
    };
    ctx.poll()?;
    let tool = rolling::solid(ctx, body, &chain, radius, &names, &[], &spec, rim)?;
    let rolled = spec
        .found
        .as_ref()
        .map(|c| c.curves.take())
        .unwrap_or_default();
    let end_cuts = rolled.ends;
    let creases: Vec<Crease> = rolled.meets.into_iter().flatten().collect();
    let mut bb = Aabb::EMPTY;
    for f in tool.face_ids() {
        let fb = crate::measure::face_box(&tool, f);
        bb.add(fb.min);
        bb.add(fb.max);
    }
    let reach = 2.0 * (bb.max - bb.min).norm();
    let mut piece = tool;

    // A free end on a plane keeps the side its edge lies on; one on a round made earlier is
    // left to that round's wall.
    let point = |v: VertexId| body.vertex(v).point;
    for &(v, i) in &ends {
        let others: Vec<FaceId> = faces_at(body, v)
            .into_iter()
            .filter(|f| !chain_faces.contains(f))
            .collect();
        let [f] = others[..] else {
            return unsupported("whose chain ends where more than one other face meets it");
        };
        if found.iter().any(|e| e.face == f) {
            continue;
        }
        if !matches!(body.face(f).surface, Surface::Plane(_)) {
            return unsupported("whose chain ends on a face that is no plane");
        }
        let at = point(v);
        let n = outward(body, f, at);
        let back = leaving(body, picked[i].edge, v).expect("checked above");
        let keep = if back.dot(n) > 0.0 { n } else { -n };
        let cut = end_cuts.iter().find(|(w, _)| *w == v).map(|(_, c)| c);
        piece = match cut {
            Some(cut) => cut_back(ctx, &piece, (at, keep), reach, cut, feature)?,
            None => clipped(
                &piece,
                &Clip::Plane { origin: at, keep },
                at,
                reach,
                feature,
            )?,
        };
    }

    // The piece's part inside the cylinder the rounds lie against cut away: so the piece has a face
    // on that surface, as each round made again does, and where the piece's contact and a round's
    // cross on it the two meet face to face there.
    let against: BTreeSet<FaceId> = found
        .iter()
        .filter_map(|e| sides[e.side].first().copied())
        .collect();
    let span = (bb.max - bb.min).norm();
    for &f in &against {
        let Surface::Cylinder(c) = &body.face(f).surface else {
            continue;
        };
        ctx.poll()?;
        let o = c.frame.origin;
        let h = (bb.center() - o).dot(c.frame.z);
        let frame = Frame::new(o + c.frame.z * (h - span), c.frame.z, c.frame.x)?;
        let inside = crate::primitive::cylinder(&frame, c.radius, 2.0 * span, feature)?;
        let facts = shared_edges(&piece, &inside);
        piece = boolean::boolean_in(ctx, &piece, &inside, boolean::Op::Difference, &facts)
            .map_err(|x| failed("its piece off the face it rolls against", x))?;
    }
    // Each round made earlier: what lies on its wall's material side or inside it, made again.
    for e in &found {
        ctx.poll()?;
        let side = *sides[e.side].first().expect("a chain has faces");
        let walls = walled(body, e, side, &bb, feature)?;
        let known = boolean::Known {
            facts: shared_edges(&piece, &walls),
            cuts: cuts_along(&piece, &walls, &creases),
            ..Default::default()
        };
        piece = boolean::boolean_known(ctx, &piece, &walls, boolean::Op::Intersection, &known)
            .map_err(|x| failed("what it keeps of its piece", x))?;
    }
    if piece.face_count() == 0 {
        return unsupported("whose piece is cut away whole");
    }
    Ok(Some((piece, creases)))
}

/// `piece` less what lies past the plane through `at` with normal `keep`, within `reach` of `at`,
/// where the piece's rolled face meets that plane along `cut`, found from the roll's own sections
/// ([`rolling::tool::Rolled::ends`]). The plane's trim of the rolled face runs on tangent to the
/// contacts' faces at its ends, as at the corner where a hub, the crown's round and the flat cut
/// across the crown meet: a trace across the fitted face can wander across the hub's circle there
/// a few microns from the corner, and which way is the rounding's. The cut is handed to the
/// boolean whole instead, for each face of the piece it lies on.
fn cut_back(
    ctx: &Ctx,
    piece: &Brep,
    (at, keep): (Point3, crate::math::Vec3),
    reach: f64,
    cut: &BSpline,
    feature: &str,
) -> Result<Brep> {
    let square = Profile::rect(Vec2::ZERO, 2.0 * reach, 2.0 * reach);
    let wrong = sweep::extrude(&square, &Frame::from_axis(at, -keep)?, reach, feature)?;
    // The box's face on the plane.
    let Some(lid) = wrong.face_ids().find(|&f| match &wrong.face(f).surface {
        Surface::Plane(pl) => {
            super::parallel(pl.frame.z, keep)
                && (pl.frame.origin - at).dot(keep).abs() <= tol::LINEAR
        }
        _ => false,
    }) else {
        return unsupported("whose end box has no face on its end's plane");
    };
    let cuts: Vec<boolean::FaceCut> = cuts_along(piece, &wrong, &[vec![cut.clone()]])
        .into_iter()
        .filter(|c| c.faces[1] == lid)
        .collect();
    let known = boolean::Known {
        cuts,
        ..Default::default()
    };
    boolean::boolean_known(ctx, piece, &wrong, boolean::Op::Difference, &known)
}

/// The refusal where `what` does not come out: the boolean's reason after it.
fn failed(what: &str, e: Error) -> Error {
    let why = match e {
        Error::Unsupported(m) | Error::Numerical(m) | Error::InvalidInput(m) => m,
        Error::InvalidResult(ms) => ms.join("; "),
        other => return other,
    };
    Error::Unsupported(format!(
        "a rolling-ball fillet over a round made earlier, but {what} does not come out: {why}"
    ))
}

/// The rounds made earlier that a chain with side faces `sides` and free ends `ends` runs over: a
/// torus face, tangent along an edge to a plane square to its axis, its wall, that meets one of the
/// chain's side faces at a convex edge, the torus lying against the chain's other side, a cylinder
/// on its axis, and either meeting the first side's face or standing at a free end of the chain.
/// Or a cylinder face, tangent along an edge to a plane along its axis, its wall, lying against
/// the chain's other side, a cylinder it touches from outside along a line, and the rest alike.
fn earlier_rounds(
    body: &Brep,
    sides: &[BTreeSet<FaceId>; 2],
    ends: &[(VertexId, usize)],
) -> Vec<Earlier> {
    let chain_faces: BTreeSet<FaceId> = sides.iter().flatten().copied().collect();
    let neighbours = |f: FaceId| -> Vec<(FaceId, crate::topo::CoedgeId)> {
        body.face(f)
            .loops
            .iter()
            .flat_map(|&lp| body.lp(lp).coedges.iter().copied())
            .filter_map(|c| run::across(body, c).map(|g| (g, c)))
            .collect()
    };
    let mut out = Vec::new();
    for face in body.face_ids() {
        let round = &body.face(face).surface;
        // The round's axis, and whether a plane with normal `n` can be its wall: square to the
        // axis for a round turned about it, along it for one that runs along it.
        let (axis, turned) = match round {
            Surface::Torus(t) => (t.frame.z, true),
            Surface::Cylinder(c) => (c.frame.z, false),
            _ => continue,
        };
        if chain_faces.contains(&face) {
            continue;
        }
        // Its wall: such a plane, which it runs on into tangentially.
        let wall = neighbours(face).into_iter().find_map(|(g, c)| {
            let fits = match &body.face(g).surface {
                Surface::Plane(p) if turned => super::parallel(p.frame.z, axis),
                Surface::Plane(p) => p.frame.z.dot(axis).abs() <= tol::ANGULAR,
                _ => false,
            };
            (!chain_faces.contains(&g) && run::tangent(body, c) && fits).then_some(g)
        });
        let Some(wall) = wall else { continue };
        for side in 0..2 {
            // The round lies against this side's surface: a cylinder on a torus's axis, or one
            // whose axis runs beside a cylinder's own.
            let Some(&against) = sides[side].first() else {
                continue;
            };
            let lies = match round {
                Surface::Torus(t) => on_axis(body, t, against),
                Surface::Cylinder(c) => against != face && beside_axis(body, c, against),
                _ => false,
            };
            if !lies {
                continue;
            }
            // Its wall meets the other side's face at a convex edge, and it meets that face or
            // stands at a free end.
            let other = &sides[1 - side];
            let crossed = neighbours(wall)
                .into_iter()
                .any(|(g, c)| other.contains(&g) && run::convex(body, c) == Some(true));
            let beside = neighbours(face)
                .into_iter()
                .any(|(g, _)| other.contains(&g))
                || ends.iter().any(|&(v, _)| faces_at(body, v).contains(&face));
            if crossed && beside {
                out.push(Earlier { face, wall, side });
            }
        }
    }
    out
}

/// Whether face `side` is a cylinder on the axis of `torus` that the torus's tube touches from
/// outside it: of radius its major radius less its minor.
fn on_axis(body: &Brep, torus: &Torus, side: FaceId) -> bool {
    let Surface::Cylinder(c) = &body.face(side).surface else {
        return false;
    };
    let q = torus.frame.origin + torus.frame.x * torus.major;
    super::parallel(c.frame.z, torus.frame.z)
        && (c.frame.origin - torus.frame.origin)
            .cross(torus.frame.z)
            .norm()
            <= tol::LINEAR
        && (c.radius + torus.minor - torus.major).abs() <= tol::LINEAR
        && (q - c.frame.origin).dot(outward(body, side, q - torus.frame.x * torus.minor)) > 0.0
}

/// Whether face `side` is a cylinder that the cylinder `round` touches from outside it along a
/// line: their axes parallel and as far apart as their radii together.
fn beside_axis(body: &Brep, round: &Cylinder, side: FaceId) -> bool {
    let Surface::Cylinder(c) = &body.face(side).surface else {
        return false;
    };
    let apart = round.frame.origin - c.frame.origin;
    let apart = apart - c.frame.z * apart.dot(c.frame.z);
    super::parallel(c.frame.z, round.frame.z)
        && (apart.norm() - c.radius - round.radius).abs() <= tol::LINEAR
        && apart.unit().is_some_and(|out| {
            let q = c.frame.origin + out * c.radius;
            apart.dot(outward(body, side, q)) > 0.0
        })
}

/// [`walled`] for a round along its axis, a cylinder on `e.face`: in the plane square to the
/// axis, the round's section between its wall and the cylinder of face `side`, run on along the
/// wall away from the round, round that cylinder from its contact to the wall's material side
/// and back under the wall, carried along the axis over what `bb` spans. One solid, with faces
/// on the wall's plane and on the side's cylinder, as the turned one has.
fn walled_along(
    body: &Brep,
    e: &Earlier,
    round: &Cylinder,
    side: FaceId,
    bb: &Aabb,
    feature: &str,
) -> Result<Brep> {
    let Surface::Cylinder(hub) = &body.face(side).surface else {
        return unsupported("whose round made earlier lies against no cylinder");
    };
    let span = (bb.max - bb.min).norm();
    let axis = round.frame.z;
    // The section's plane through the round's axis: x and y square to the axis.
    let (ex, ey) = (round.frame.x, axis.cross(round.frame.x));
    let low = (0..8)
        .map(|i| {
            let q = Point3::new(
                if i & 1 == 0 { bb.min.x } else { bb.max.x },
                if i & 2 == 0 { bb.min.y } else { bb.max.y },
                if i & 4 == 0 { bb.min.z } else { bb.max.z },
            );
            (q - round.frame.origin).dot(axis)
        })
        .fold(f64::INFINITY, f64::min);
    let base = round.frame.origin + axis * (low - 0.25 * span);
    let to2 = |p: Point3| Vec2::new((p - base).dot(ex), (p - base).dot(ey));
    let flat = |v: crate::math::Vec3| Vec2::new(v.dot(ex), v.dot(ey));
    let centre = base;
    // The wall's contact and outward normal, and the side's contact.
    let (p1, n1) = {
        let s = &body.face(e.wall).surface;
        let uv = s.project(centre);
        let p = s.eval(uv.x, uv.y);
        (p, outward(body, e.wall, p))
    };
    let h = to2(hub.frame.origin);
    let (c, a) = (to2(centre), to2(p1));
    let off = (c - h).norm();
    if off <= tol::LINEAR {
        return unsupported("whose round made earlier stands on its side's axis");
    }
    let toward = (c - h) * (1.0 / off);
    let b = h + toward * hub.radius;
    let m = flat(n1);
    // Along the wall away from the side's cylinder.
    let along = Vec2::new(-m.y, m.x);
    let away = if along.dot(a - b) > 0.0 {
        along
    } else {
        -along
    };
    let angle = |p: Vec2, o: Vec2| (p.y - o.y).atan2(p.x - o.x);
    let turn = |from: f64, to: f64| {
        let mut sweep = to - from;
        if sweep > PI {
            sweep -= TAU;
        } else if sweep < -PI {
            sweep += TAU;
        }
        sweep
    };
    let start = angle(a, c);
    let sweep = turn(start, angle(b, c));
    // Round the side's cylinder from its contact toward the wall's material side.
    let from = angle(b, h);
    let tangent = Vec2::new(-toward.y, toward.x);
    let way = if tangent.dot(m) < 0.0 { 1.0 } else { -1.0 };
    // As far round it as the piece reaches, and a quarter of a radian on: a chain with a round
    // at each end has its whole piece on this one's side but for what lies past its wall.
    let mut reach = 0.0f64;
    for i in 0..8 {
        let q = to2(Point3::new(
            if i & 1 == 0 { bb.min.x } else { bb.max.x },
            if i & 2 == 0 { bb.min.y } else { bb.max.y },
            if i & 4 == 0 { bb.min.z } else { bb.max.z },
        ));
        reach = reach.max(way * turn(from, angle(q, h)));
    }
    let reach = reach + 0.25;
    if reach >= 0.8 * PI {
        return unsupported("whose piece goes most of the way round what its round lies against");
    }
    let round_by = way * reach;
    let d = h + Vec2::new((from + round_by).cos(), (from + round_by).sin()) * hub.radius;
    // Back from the side's cylinder straight out from its axis, then round to the wall's far end
    // behind the wall.
    let off = d + (d - h) * (span / hub.radius);
    let (out, back) = (a + away * span, a + away * span - m * span);
    let name = "round";
    let profile = Profile::outline(vec![
        NamedSegment::line(out, a, name),
        NamedSegment::arc(c, round.radius, start, sweep, name),
        NamedSegment::arc(h, hub.radius, from, round_by, name),
        NamedSegment::line(d, off, name),
        NamedSegment::line(off, back, name),
        NamedSegment::line(back, out, name),
    ]);
    let frame = Frame::new(base, axis, ex)?;
    let mut solid = sweep::extrude(&profile, &frame, 1.5 * span, feature)?;
    let problems = check::check(&solid);
    if !problems.is_empty() {
        return unsupported(&format!(
            "whose round made earlier, made again, does not check: {}",
            problems[0]
        ));
    }
    for f in solid.face_ids().collect::<Vec<_>>() {
        let s = &solid.face(f).surface;
        let names = [e.face, e.wall]
            .into_iter()
            .find(|&g| crate::boolean::same_domain(s, &body.face(g).surface))
            .map(|g| body.face(g).names.clone())
            .unwrap_or_default();
        solid.face_mut(f).names = names;
    }
    Ok(solid)
}

/// What lies on the material's side of the wall of the torus on `e.face` or inside that round,
/// made again whole about `bb`: in the torus's meridian, the round's section between its wall and
/// the cylinder of face `side` on its axis, run on along the wall away from the round, down that
/// cylinder from its contact and back under the wall, turned about the axis over the angle `bb`
/// spans. One solid, with faces on the wall's plane and the cylinder: where the piece's contact
/// runs over the cylinder it lies on that face, which the booleans are told, and the two contacts
/// meet on it face to face rather than at a point where faces behind them cross.
fn walled(body: &Brep, e: &Earlier, side: FaceId, bb: &Aabb, feature: &str) -> Result<Brep> {
    let t = match &body.face(e.face).surface {
        Surface::Torus(t) => t,
        Surface::Cylinder(c) => return walled_along(body, e, c, side, bb, feature),
        _ => unreachable!("an earlier round is a torus or a cylinder"),
    };
    let span = (bb.max - bb.min).norm();
    // The meridian through the middle of `bb`: x away from the axis, y along it.
    let (base, axis) = (t.frame.origin, t.frame.z);
    let rel = bb.center() - base;
    let Some(across) = (rel - axis * rel.dot(axis)).unit() else {
        return unsupported("whose round made earlier turns about the piece's middle");
    };
    let centre = base + across * t.major;
    // Each contact and outward normal: on the wall's plane, and on the side's cylinder.
    let foot = |f: FaceId| {
        let s = &body.face(f).surface;
        let uv = s.project(centre);
        let p = s.eval(uv.x, uv.y);
        (p, outward(body, f, p))
    };
    let (p1, n1) = foot(e.wall);
    let (p2, _) = foot(side);
    let to2 = |p: Point3| Vec2::new((p - base).dot(across), (p - base).dot(axis));
    let (c, a, b) = (to2(centre), to2(p1), to2(p2));
    let m = Vec2::new(n1.dot(across), n1.dot(axis));
    // Along the wall away from the axis, and the arc from the wall's contact to the side's.
    let away = Vec2::new(1.0, 0.0);
    let angle = |p: Vec2| (p.y - c.y).atan2(p.x - c.x);
    let start = angle(a);
    let mut sweep = angle(b) - start;
    if sweep > PI {
        sweep -= TAU;
    } else if sweep < -PI {
        sweep += TAU;
    }
    let name = "round";
    let (out, down) = (a + away * span, b - m * span);
    let profile = Profile::outline(vec![
        NamedSegment::line(out, a, name),
        NamedSegment::arc(c, t.minor, start, sweep, name),
        NamedSegment::line(b, down, name),
        NamedSegment::line(down, out - m * span, name),
        NamedSegment::line(out - m * span, out, name),
    ]);
    // Turned about the axis over the angle the piece spans, with some to spare.
    let mut half = 0.0f64;
    for i in 0..8 {
        let q = Point3::new(
            if i & 1 == 0 { bb.min.x } else { bb.max.x },
            if i & 2 == 0 { bb.min.y } else { bb.max.y },
            if i & 4 == 0 { bb.min.z } else { bb.max.z },
        ) - base;
        let radial = q - axis * q.dot(axis);
        half = half.max(
            axis.dot(across.cross(radial))
                .atan2(across.dot(radial))
                .abs(),
        );
    }
    let half = half + 0.25;
    let mut solid = if half >= PI {
        let frame = Frame::new(base, across.cross(axis), across)?;
        sweep::revolve(&profile, &frame, base, axis, TAU, feature)?
    } else {
        let (s, co) = (-half).sin_cos();
        let first = across * co + axis.cross(across) * s;
        let frame = Frame::new(base, first.cross(axis), first)?;
        sweep::revolve(&profile, &frame, base, axis, 2.0 * half, feature)?
    };
    let problems = check::check(&solid);
    if !problems.is_empty() {
        return unsupported(&format!(
            "whose round made earlier, made again, does not check: {}",
            problems[0]
        ));
    }
    // The face on the torus carries the round's names, and the one on the wall's plane the
    // wall's; the rest lie inside the body.
    for f in solid.face_ids().collect::<Vec<_>>() {
        let s = &solid.face(f).surface;
        let names = [e.face, e.wall]
            .into_iter()
            .find(|&g| crate::boolean::same_domain(s, &body.face(g).surface))
            .map(|g| body.face(g).names.clone())
            .unwrap_or_default();
        solid.face_mut(f).names = names;
    }
    Ok(solid)
}
