//! A rolling-ball fillet along a chain whose runs, at each of its ends and each sharp corner it
//! turns, run on into the walls that close its groove: a pocket's floor round, along the floor
//! and its walls, ending against the pocket's end walls and turning at its inner corners and at
//! the creases where its floor meets a ramp. Each run is rolled alone as a closed solid, run on
//! past both ends ([`rolling::solid`]), and joined to the body whole, as swept pieces cross at a
//! concave corner. Run on past an end, a run's piece lies behind the walls there, inside the
//! body, which takes it in; in front of them it is what the ball rolled on past the end and
//! trimmed by those walls' surfaces keeps, the fillet's own corner where the ball can roll no
//! further. A convex chain whose runs end and turn at convex corners is the same turned inside
//! out: each piece runs on into the air and is cut from the body.
//!
//! The body behind a wall may be thinner than the run on past it: a tub's side 2 thick behind
//! the wall its floor round ends against. Past the plane square to the chain at an end, a piece
//! is first cut back to the open side of each flat wall there ([`past_the_walls`]), so nothing
//! of it reaches through the wall and out of the far side.
//!
//! Where a run ends against a narrow face, its contact reaches past it, onto the face beyond: a
//! pocket's corner whose walls are joined by a strip narrower than the fillet. A trim by the end
//! face alone would leave the contact on the next face's edge, off the end face; run on into the
//! walls, the piece is cut by all of them at once.
//!
//! The ends and corners this takes are those where every other edge at the vertex bends as the
//! chain's edges do: concave about a concave chain, so the walls there close round the groove,
//! and convex about a convex one. Every piece is checked, as [`super::rolled_cross`] checks its
//! own, to lie behind its contacts on the side of the body's faces the boolean takes in, and,
//! past its ends, to roll no ball the walls there do not stop.

use std::collections::BTreeSet;

use super::{
    Kind, Picked, RimOther, Rims, SIDE_MARK, faces_at, leaving, outward, rim_spills, rolling, run,
    shared_edges, sides_on_body, spilled,
};
use crate::{
    Error, Result, boolean,
    boolean::domain::Where,
    check,
    ctx::Ctx,
    geom::Surface,
    hash::HashMap,
    math::Point3,
    rays::{Rays, Side},
    tol,
    topo::{Brep, FaceId, FaceName, OnFace, VertexId},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "a rolling-ball fillet run on into the walls at its ends, {why}"
    )))
}

/// The fillet of `radius` along the picked edges `group` of `picked`, each run between its sharp
/// corners and ends rolled on into the walls there, or none where the chain is not such a one:
/// closed with no sharp corner, of edges that bend both ways, or with an end or corner where some
/// other edge bends the other way.
#[allow(clippy::too_many_arguments)]
pub(super) fn blend(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    group: &[usize],
    radius: f64,
    kind: Kind,
    rim: Rims,
    feature: &str,
) -> Result<Option<Brep>> {
    #[cfg(test)]
    if rolling::pinned() {
        return Ok(None);
    }
    // The group's edges at each vertex.
    let mut at: HashMap<VertexId, Vec<usize>> = HashMap::default();
    for &i in group {
        let e = body.edge(picked[i].edge);
        if e.start == e.end {
            return Ok(None);
        }
        at.entry(e.start).or_default().push(i);
        at.entry(e.end).or_default().push(i);
    }
    // Every edge bends the same way.
    let concave = match run::convex(body, picked[group[0]].coedges[0]) {
        Some(convex) => !convex,
        None => return Ok(None),
    };
    if group
        .iter()
        .any(|&i| run::convex(body, picked[i].coedges[0]) != Some(!concave))
    {
        return Ok(None);
    }
    // Runs: edges joined across the vertices where the chain goes straight on. The others, its
    // ends and sharp corners, are where the runs stop.
    let mut run_of: HashMap<usize, usize> = group.iter().map(|&i| (i, i)).collect();
    fn root(run_of: &HashMap<usize, usize>, mut i: usize) -> usize {
        while run_of[&i] != i {
            i = run_of[&i];
        }
        i
    }
    let mut stops: Vec<VertexId> = Vec::new();
    let mut vertices: Vec<VertexId> = at.keys().copied().collect();
    vertices.sort();
    for &v in &vertices {
        match at[&v][..] {
            [_] => stops.push(v),
            [i, j] => {
                let (Some(a), Some(b)) = (
                    leaving(body, picked[i].edge, v),
                    leaving(body, picked[j].edge, v),
                ) else {
                    return Ok(None);
                };
                if (a + b).norm() > 0.1 {
                    stops.push(v);
                } else {
                    let (ri, rj) = (root(&run_of, i), root(&run_of, j));
                    run_of.insert(ri, rj);
                }
            }
            _ => return Ok(None),
        }
    }
    if stops.is_empty() {
        return Ok(None);
    }
    // At every stop, each other edge bends as the chain does: its walls close round the groove.
    let chain_edges: BTreeSet<_> = group.iter().map(|&i| picked[i].edge).collect();
    for &v in &stops {
        for c in body.coedge_ids() {
            let e = body.coedge(c).edge;
            let x = body.edge(e);
            if body.coedge_start(c) != v || chain_edges.contains(&e) || x.start == x.end {
                continue;
            }
            if run::convex(body, c) != Some(!concave) {
                return Ok(None);
            }
        }
    }
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut index: HashMap<usize, usize> = HashMap::default();
    for &i in group {
        let r = root(&run_of, i);
        let k = *index.entry(r).or_insert_with(|| {
            runs.push(Vec::new());
            runs.len() - 1
        });
        runs[k].push(i);
    }

    let point = |v: VertexId| body.vertex(v).point;
    // How wide a fillet of `radius` is across picked edge `i` at `at`: the strip a ball between
    // two planes meeting at that angle takes.
    let width = |i: usize, at: Point3| {
        let [f, g] = picked[i].faces;
        let c = outward(body, f, at)
            .dot(outward(body, g, at))
            .clamp(-1.0, 1.0);
        radius * (0.5 * c.acos()).tan().min(4.0)
    };
    let lift = 0.1 * radius;
    let names_of = |i: usize| -> BTreeSet<FaceName> {
        picked[i]
            .pairs
            .iter()
            .map(|&p| kind.face_name(feature, p))
            .collect()
    };
    let mut blend_names: BTreeSet<FaceName> = BTreeSet::new();
    for &i in group {
        blend_names.extend(names_of(i));
    }
    // Each run made as a solid, run on past each end across every face there, the walls of the
    // run beyond a corner among them, far enough for its whole section to pass behind them.
    let mut pieces: Vec<Brep> = Vec::with_capacity(runs.len());
    let mut keeps: Vec<Option<usize>> = Vec::with_capacity(runs.len());
    let mut totals: Vec<f64> = Vec::with_capacity(runs.len());
    for members in &runs {
        ctx.poll()?;
        let chain: Vec<Picked> = members.iter().map(|&i| picked[i].clone()).collect();
        let names: Vec<BTreeSet<FaceName>> = members.iter().map(|&i| names_of(i)).collect();
        // The side kept on its face: one plane all along, the one the runs beyond its corners do
        // not share where both are.
        let one_plane = |k: usize| {
            let f = chain[0].faces[k];
            chain.iter().all(|pk| pk.faces[k] == f)
                && matches!(body.face(f).surface, Surface::Plane(_))
        };
        let candidates: Vec<usize> = (0..2).filter(|&k| one_plane(k)).collect();
        let shared = |k: usize| {
            let f = chain[0].faces[k];
            group
                .iter()
                .any(|&j| !members.contains(&j) && picked[j].faces.contains(&f))
        };
        // Where neither side is, the piece is closed off both its faces, behind both contacts
        // ([`rolling::tool::Spec::keep`]).
        let keep = match candidates[..] {
            [k] => Some(k),
            [a, b] => Some(if shared(a) { b } else { a }),
            _ => None,
        };
        let mut far = 0.0f64;
        for &i in members {
            let e = body.edge(picked[i].edge);
            for v in [e.start, e.end] {
                if !stops.contains(&v) {
                    continue;
                }
                let along = leaving(body, picked[i].edge, v).expect("checked above");
                let at_v = point(v);
                for f in faces_at(body, v) {
                    if picked[i].faces.contains(&f) {
                        continue;
                    }
                    let sine = along.dot(outward(body, f, at_v)).abs().max(0.2);
                    far = far.max(2.0 * (width(i, at_v) + 2.0 * lift) / sine);
                }
            }
        }
        let spec = rolling::tool::Spec {
            run: far + 0.25 * radius,
            run_at: Vec::new(),
            keep,
            lift,
            join: true,
            own_past: false,
            against: Vec::new(),
            found: None,
        };
        let piece = rolling::solid(ctx, body, &chain, radius, &names, &[], &spec, rim)?;
        let mut piece = past_the_walls(ctx, body, picked, members, &stops, piece, concave)?;
        // Rolled on its faces run on past their rims, the piece ends on the faces beyond them.
        if rim.other == RimOther::Extend {
            let spills = rim_spills(body, &chain, &piece, radius)?;
            piece = spilled(body, piece, &spills, feature)?;
        }
        pieces.push(piece);
        keeps.push(keep);
        totals.push(
            chain
                .iter()
                .map(|pk| {
                    let x = body.edge(pk.edge);
                    x.range.1 - x.range.0
                })
                .sum(),
        );
    }
    // Every piece's faces behind its contacts lie inside the body where it adds material, and
    // outside it where it takes material away.
    let rays = Rays::new(body)?;
    for piece in &pieces {
        for f in piece.face_ids() {
            if !piece
                .face(f)
                .names
                .iter()
                .any(|n| n.feature == rolling::tool::MARK && n.face == "behind")
            {
                continue;
            }
            let dom = boolean::face_domain(piece, f);
            let s = &piece.face(f).surface;
            let ((u0, u1), (v0, v1)) = match s {
                Surface::Nurbs(n) => n.domain(),
                _ => continue,
            };
            for i in 1..8 {
                for j in 1..4 {
                    let q = s.eval(
                        u0 + (u1 - u0) * i as f64 / 8.0,
                        v0 + (v1 - v0) * j as f64 / 4.0,
                    );
                    if !matches!(dom.locate(q), Where::Inside(_)) {
                        continue;
                    }
                    let wrong = match rays.side(q) {
                        Side::Inside => !concave,
                        Side::Outside => concave,
                        _ => false,
                    };
                    if wrong {
                        return unsupported(
                            "whose piece reaches past the body behind its contacts",
                        );
                    }
                }
            }
        }
    }
    // Run on past its ends, every ball of a piece is stopped by the body: it reaches into the
    // walls there where the piece adds material, and out of the body where it takes material
    // away. A ball that rolls on clear of them would leave the piece standing past the walls'
    // groove, where no ball is stopped and the fillet has ended. Each is the circle through its
    // section's ends and middle, tried at 26 points round it a hair inside its radius.
    let mut round: Vec<crate::math::Vec3> = Vec::with_capacity(26);
    for x in [-1.0f64, 0.0, 1.0] {
        for y in [-1.0f64, 0.0, 1.0] {
            for z in [-1.0f64, 0.0, 1.0] {
                if let Some(d) = crate::math::Vec3::new(x, y, z).unit() {
                    round.push(d * (0.999 * radius));
                }
            }
        }
    }
    for (piece, &total) in pieces.iter().zip(&totals) {
        for f in piece.face_ids() {
            let names = &piece.face(f).names;
            if names.is_empty() || !names.iter().all(|n| blend_names.contains(n)) {
                continue;
            }
            let Surface::Nurbs(s) = &piece.face(f).surface else {
                continue;
            };
            let ((u0, u1), _) = s.domain();
            for k in 0..8 {
                let u = u0 + (u1 - u0) * (k as f64 + 0.5) / 8.0;
                if (0.0..=total).contains(&u) {
                    continue;
                }
                let [a, m, b] = [0.0, 0.5, 1.0].map(|v| s.eval(u, v));
                let Some(centre) = circumcentre(a, m, b) else {
                    continue;
                };
                let stopped = round.iter().any(|&d| match rays.side(centre + d) {
                    Side::Inside => concave,
                    Side::Outside => !concave,
                    _ => true,
                });
                if !stopped {
                    return unsupported("whose ball rolls on clear of the walls past its end");
                }
            }
        }
    }
    // The kept side lies on its face of the body; every other face but the blend's is cut away.
    let first_of: Vec<usize> = runs.iter().map(|m| m[0]).collect();
    let mut out = body.clone();
    // A piece closed off both its faces lies on neither, and its contacts are found on the
    // body's faces whole, before the other pieces cut them: those go first.
    let mut order: Vec<(usize, Brep)> = pieces.into_iter().enumerate().collect();
    order.sort_by_key(|(r, _)| keeps[*r].is_some());
    let round = FaceName::new(rolling::tool::MARK, "round");
    for (r, mut piece) in order {
        ctx.poll()?;
        for f in piece.face_ids().collect::<Vec<FaceId>>() {
            let names = &piece.face(f).names;
            let kept = names
                .iter()
                .any(|n| n.feature == rolling::tool::MARK && n.face == "keep");
            let blend = !names.is_empty() && names.iter().all(|n| blend_names.contains(n));
            let spilled = names.iter().any(|n| n.feature == SIDE_MARK);
            piece.face_mut(f).names = if spilled {
                names.clone()
            } else if let (true, Some(k)) = (kept, keeps[r]) {
                BTreeSet::from([FaceName::new(SIDE_MARK, format!("{}_{}", first_of[r], k))])
            } else if blend {
                names.iter().cloned().chain([round.clone()]).collect()
            } else {
                BTreeSet::new()
            };
        }
        let (tool, mut facts) = sides_on_body(piece, body, picked, &out);
        // Its contacts lie on the faces of the body they touch.
        let touching = shared_edges(&out, &tool);
        facts.on_face.extend(touching.on_face);
        if keeps[r].is_none() {
            let faces: BTreeSet<FaceId> = runs[r].iter().flat_map(|&i| picked[i].faces).collect();
            facts
                .on_face
                .extend(contacts_on_body(&tool, body, &faces, &out));
        }
        let op = if concave {
            boolean::Op::Union
        } else {
            boolean::Op::Difference
        };
        out = boolean::boolean_in(ctx, &out, &tool, op, &facts).map_err(|e| match e {
            Error::Canceled => e,
            e => Error::Unsupported(format!(
                "a rolling-ball fillet run on into the walls at its ends, whose piece does not \
                 join the body: {e}"
            )),
        })?;
        // A curved end wall can bend back into the piece's run on past a gap its whole section
        // clears, and the piece would round the body again there, away from the run.
        if patches(&out, &round, &blend_names) > 1 {
            return unsupported("whose piece rounds the body again past a gap beyond its end");
        }
        out.rename_faces(|n| (*n != round).then(|| n.clone()));
    }
    let problems = check::check(&out);
    if !problems.is_empty() {
        return unsupported(&format!("whose result does not check: {}", problems[0]));
    }
    Ok(Some(out))
}

/// `piece`, the run `members` rolled on past its ends, less what it reaches past the plane of
/// each flat wall at an end in `stops`: behind the wall where the piece adds material, in front
/// of it where it takes material away. The fillet's own corner, where the ball can roll no
/// further, lies on the open side of every wall there, and what lies past one belongs to the
/// body there or, where the body behind the wall is thinner than the run on, to neither. Only
/// what lies past the plane square to the chain at the end is taken: the run before it is the
/// fillet's, which a wall's plane run on may cross.
fn past_the_walls(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    members: &[usize],
    stops: &[VertexId],
    mut piece: Brep,
    concave: bool,
) -> Result<Brep> {
    for &i in members {
        let e = body.edge(picked[i].edge);
        for v in [e.start, e.end] {
            if !stops.contains(&v) {
                continue;
            }
            let Some(along) = leaving(body, picked[i].edge, v) else {
                continue;
            };
            let at = body.vertex(v).point;
            for f in faces_at(body, v) {
                if picked[i].faces.contains(&f)
                    || !matches!(body.face(f).surface, Surface::Plane(_))
                {
                    continue;
                }
                ctx.poll()?;
                let n = outward(body, f, at);
                let wall = boolean::half_space(&piece, at, if concave { -n } else { n })?;
                let past = boolean::half_space(&piece, at, -along)?;
                let cut = boolean::intersection(&wall, &past)?;
                piece = boolean::difference(&piece, &cut)?;
            }
        }
    }
    Ok(piece)
}

/// The facts that the contact edges of `tool`, a piece closed off both its faces behind its
/// contacts ([`rolling::tool::Spec::keep`] none), lie on the faces of `out` on the surfaces of the
/// chain's faces `faces` of `body` they touch: no side of such a piece lies on a face for
/// [`sides_on_body`] to tell, and the boolean is told its contacts are on the body instead. An
/// edge lies on a face where its middle lies on the face's surface, inside the face.
pub(super) fn contacts_on_body(
    tool: &Brep,
    body: &Brep,
    faces: &BTreeSet<FaceId>,
    out: &Brep,
) -> Vec<OnFace> {
    let mut on = Vec::new();
    let walls: Vec<FaceId> = out
        .face_ids()
        .filter(|&g| {
            faces
                .iter()
                .any(|&f| boolean::same_domain(&out.face(g).surface, &body.face(f).surface))
        })
        .collect();
    for e in tool.edge_ids() {
        let x = tool.edge(e);
        let Some(c) = &x.curve else { continue };
        let mid = c.eval(0.5 * (x.range.0 + x.range.1));
        for &g in &walls {
            let s = &out.face(g).surface;
            let uv = s.project(mid);
            if s.eval(uv.x, uv.y).dist(mid) > tol::LINEAR
                || boolean::face_domain(out, g).locate(mid) == Where::Outside
            {
                continue;
            }
            on.push(OnFace {
                side: 1,
                edge: e,
                face: g,
            });
        }
    }
    on
}

/// How many patches the faces of `body` named `mark` make, any two in one where they share a
/// vertex, as do faces named by any of `rounds` they touch: a run's round can meet its own other
/// faces only at the point where its contacts cross, and can be cut in two by another run's round
/// it crosses past a corner.
pub(super) fn patches(body: &Brep, mark: &FaceName, rounds: &BTreeSet<FaceName>) -> usize {
    let mut left: Vec<(bool, BTreeSet<VertexId>)> = body
        .face_ids()
        .filter(|&f| body.face(f).names.iter().any(|n| rounds.contains(n)))
        .map(|f| {
            let loops = body.face(f).loops.iter().map(|&lp| body.lp(lp));
            let vertices = loops.flat_map(|l| l.coedges.iter().map(|&c| body.coedge_start(c)));
            (body.face(f).names.contains(mark), vertices.collect())
        })
        .collect();
    let mut count = 0;
    while let Some((mut marked, mut patch)) = left.pop() {
        while let Some(k) = left.iter().position(|(_, f)| !f.is_disjoint(&patch)) {
            let (m, f) = left.swap_remove(k);
            marked |= m;
            patch.extend(f);
        }
        count += usize::from(marked);
    }
    count
}

/// The centre of the circle through `a`, `b` and `c`, or none where they lie on a line.
fn circumcentre(a: Point3, b: Point3, c: Point3) -> Option<Point3> {
    let (u, v) = (b - a, c - a);
    let n = u.cross(v);
    let nn = n.dot(n);
    if nn <= 1e-24 {
        return None;
    }
    Some(a + (n.cross(u) * v.dot(v) + v.cross(n) * u.dot(u)) / (2.0 * nn))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use crate::{
        blend::{fillet, force_rolling},
        boolean::difference,
        check,
        math::{Frame, Vec2, Vec3},
        measure,
        mesh::{self, MeshOptions},
        numeric::gauss_fixed,
        primitive::block,
        profile::{NamedSegment, Profile},
        sweep::extrude,
        topo::Brep,
    };

    /// The round's radius, and the pocket's floor's height.
    const R: f64 = 1.0;
    const FLOOR: f64 = 4.0;

    /// A block 30 × 20 × 10 with a pocket sunk 6 into its top over x in [5, 25], y in [5, 15], its
    /// upright corners cut by chamfers whose legs are `leg` long where it is not zero. The
    /// pocket's walls are named `front` (y = 5), `right`, `back` and `left`, its chamfers `cut`.
    fn pocketed(leg: f64) -> Brep {
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = block(&at, Vec3::new(30.0, 20.0, 10.0), "b").unwrap();
        let p = Vec2::new;
        let corners = [
            (p(5.0, 5.0), p(1.0, 0.0), "front"),
            (p(25.0, 5.0), p(0.0, 1.0), "right"),
            (p(25.0, 15.0), p(-1.0, 0.0), "back"),
            (p(5.0, 15.0), p(0.0, -1.0), "left"),
        ];
        let mut outline = Vec::new();
        for (k, &(c, along, name)) in corners.iter().enumerate() {
            let (next, onward, _) = corners[(k + 1) % 4];
            let (from, to) = (c + along * leg, next - along * leg);
            outline.push(NamedSegment::line(from, to, name));
            if leg > 0.0 {
                outline.push(NamedSegment::line(to, next + onward * leg, "cut"));
            }
        }
        let sunk = Frame::new(Vec3::new(0.0, 0.0, FLOOR), Vec3::Z, Vec3::X).unwrap();
        let pocket = extrude(&Profile::outline(outline), &sunk, 7.0, "pocket").unwrap();
        difference(&body, &pocket).unwrap()
    }

    /// The floor's edges with the walls `walls` rounded `R`, made by the rolling ball.
    fn rounded(body: &Brep, walls: &[&str]) -> Brep {
        let names: Vec<String> = walls.iter().map(|w| format!("pocket.{w}")).collect();
        let pairs: Vec<(&str, &str)> = names.iter().map(|w| ("pocket.start", w.as_str())).collect();
        force_rolling(true);
        let out = fillet(body, &pairs, R, "w");
        force_rolling(false);
        out.unwrap()
    }

    /// The result valid and watertight.
    fn sound(b: &Brep) {
        let issues = check::check(b);
        assert!(issues.is_empty(), "{issues:?}");
        let m = mesh::tessellate(b, &MeshOptions::new(0.05, 0.3)).unwrap();
        for s in b.solid_ids() {
            assert!(mesh::report(b, &m, s).watertight());
        }
    }

    /// The largest distance of any point of the round's faces, at even steps of their
    /// parameters, from the nearest ball `R` round a point of the lines its centres run on, `R`
    /// off the floor and off each wall in `walls` (`front`, `right`, `back` or `left`).
    fn off_balls(b: &Brep, walls: &[&str]) -> f64 {
        let mut worst = 0.0f64;
        for f in b.face_ids() {
            if !b.face(f).names.iter().any(|n| n.feature == "w") {
                continue;
            }
            for p in super::super::rolling::tool::points_on(b, f) {
                {
                    let off = walls
                        .iter()
                        .map(|&w| {
                            let across = match w {
                                "front" => p.y - (5.0 + R),
                                "back" => p.y - (15.0 - R),
                                "left" => p.x - (5.0 + R),
                                _ => p.x - (25.0 - R),
                            };
                            (across.hypot(p.z - (FLOOR + R)) - R).abs()
                        })
                        .fold(f64::INFINITY, f64::min);
                    worst = worst.max(off);
                }
            }
        }
        worst
    }

    /// The round's section in the corner of a wall standing on the floor: the square of side `R`
    /// less the quarter disk, `R²(1 − π/4)`.
    fn area() -> f64 {
        R * R * (1.0 - PI / 4.0)
    }

    /// The section's height at `y` off the wall, `R − √(2Ry − y²)`.
    fn height(y: f64) -> f64 {
        R - (2.0 * R * y - y * y).max(0.0).sqrt()
    }

    #[test]
    fn a_pocket_floor_s_round_ending_on_narrow_chamfers_runs_on_into_the_end_walls() {
        // The pocket's front and back edges along its floor, rounded alone: each ends on a chamfer
        // 0.3 across, narrower than the round, whose contact on the floor runs on past it onto the
        // end wall. Each run is rolled on into the walls there and joined whole: behind them the
        // body takes it in; in front of the chamfer it fills the pocket's corner, a section's
        // point y off the side wall reaching min(y, 0.3) past the chamfer's foot. So each round
        // adds its section along its edge and, at each end, ∫ h(y)·min(y, 0.3) dy over y in
        // [0, R], by Gauss–Legendre quadrature (Davis and Rabinowitz, Methods of Numerical
        // Integration, 1984) in w = √y, where the height h turns fast at the wall.
        let leg = 0.3;
        let body = pocketed(leg);
        let out = rounded(&body, &["front", "back"]);
        sound(&out);
        assert!(off_balls(&out, &["front", "back"]) < 1e-6);
        let mut corner = |w: f64| {
            let y = w * w;
            height(y) * y.min(leg) * 2.0 * w
        };
        let knee = leg.sqrt();
        let end = gauss_fixed(&mut corner, 0.0, knee, 24) + gauss_fixed(&mut corner, knee, 1.0, 24);
        let coarse =
            gauss_fixed(&mut corner, 0.0, knee, 16) + gauss_fixed(&mut corner, knee, 1.0, 16);
        assert!((end - coarse).abs() < 1e-12, "{end} {coarse}");
        let expected = 2.0 * (area() * (20.0 - 2.0 * leg) + 2.0 * end);
        let added = measure::volume(&out) - measure::volume(&body);
        assert!((added - expected).abs() < 1e-6, "{added} {expected}");
    }

    #[test]
    fn a_pocket_floor_s_round_turning_its_inner_corners_crosses_there_as_swept_ones() {
        // The whole rim of the pocket's floor, rolled though a section sweeps each edge: at each
        // inner corner each run rolls on into the next wall, and what both runs fill there they
        // share, R³(5/3 − π/2), as two swept rounds crossing at a corner do: the cube of side R in
        // the corner, less the two quarter cylinders, ∫ (R − √(R² − t²))² dt over t in [0, R].
        let body = pocketed(0.0);
        let walls = ["front", "right", "back", "left"];
        let out = rounded(&body, &walls);
        sound(&out);
        assert!(off_balls(&out, &walls) < 1e-6);
        let expected = area() * 2.0 * (20.0 + 10.0) - 4.0 * R.powi(3) * (5.0 / 3.0 - PI / 2.0);
        let added = measure::volume(&out) - measure::volume(&body);
        assert!((added - expected).abs() < 1e-6, "{added} {expected}");
    }

    #[test]
    fn a_lens_s_round_between_its_two_cylinders_runs_on_into_the_air_past_its_ends() {
        // A prism 20 high on a lens, the common part of two disks of radius 10 whose centres
        // a = (−6, 0) and b = (6, 0) lie 12 apart, its tips at (0, ±8). The loop of its edge at
        // each tip, where the two cylinders meet, and of the arc of a's cylinder round its top and
        // its bottom, is rounded `R`: the edges at the tips run between two cylinders, so neither
        // side is a plane and each run is closed off both its faces; at the loop's four corners
        // each run carries on into the air past the other's wall and the two are cut one after
        // the other. So the volume taken is each run's alone less what each two take at a corner:
        //
        // - At a tip, the region `T` between the two circles and the ball's circle of radius `R`
        //   touching both, centre c = (0, √((10 − R)² − 36)), all along the height: in polar
        //   coordinates about c, `∫∫ s ds dφ` from `R` out to where the ray leaves the lens.
        // - Round the arc, at each radius `r` from a within `R` of its wall, the height
        //   `h(r) = R − √(R² − (r − 10 + R)²)` taken under the top over the angle `Θ(r)` the
        //   circle of radius `r` keeps inside b's disk, `2 acos((r² + 12² − 10²)/(24 r))`.
        // - At a corner, `∫∫ h(r_a) dA` over `T`, the arc's height over the tip's region.
        //
        // Each by Gauss–Legendre quadrature (Davis and Rabinowitz, Methods of Numerical
        // Integration, 1984), each square root at a wall taken out by `s = s₁ − t²`.
        let (rho, half, height): (f64, f64, f64) = (10.0, 6.0, 20.0);
        let tip = (rho * rho - half * half).sqrt();
        let p = Vec2::new;
        let open = (tip / half).atan();
        let outline = Profile::outline(vec![
            NamedSegment::arc(p(-half, 0.0), rho, -open, 2.0 * open, "a"),
            NamedSegment::arc(p(half, 0.0), rho, PI - open, 2.0 * open, "b"),
        ]);
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = extrude(&outline, &at, height, "lens").unwrap();
        let pairs = [
            ("lens.a", "lens.b"),
            ("lens.end", "lens.a"),
            ("lens.start", "lens.a"),
        ];
        force_rolling(true);
        let out = fillet(&body, &pairs, R, "w");
        force_rolling(false);
        let out = out.unwrap();
        sound(&out);

        // Every point of the round on a ball: about the tips' vertical lines of centres, or the
        // circles of centres round a's axis under the top and over the bottom.
        let yc = ((rho - R).powi(2) - half * half).sqrt();
        let mut worst = 0.0f64;
        for f in out.face_ids() {
            if !out.face(f).names.iter().any(|n| n.feature == "w") {
                continue;
            }
            for q in super::super::rolling::tool::points_on(&out, f) {
                {
                    let ra = (q.x + half).hypot(q.y);
                    let off = [
                        (q.x.hypot(q.y - yc) - R).abs(),
                        (q.x.hypot(q.y + yc) - R).abs(),
                        ((ra - (rho - R)).hypot(q.z - (height - R)) - R).abs(),
                        ((ra - (rho - R)).hypot(q.z - R) - R).abs(),
                    ]
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                    worst = worst.max(off);
                }
            }
        }
        assert!(worst < 1e-6, "{worst}");

        let h = |r: f64| {
            let x = (r - (rho - R)).clamp(0.0, R);
            R - (R * R - x * x).max(0.0).sqrt()
        };
        let (wx, wy) = (half, yc);
        // Where the ray from c at angle φ leaves the lens, and the angle of the ball's contact
        // with a's wall; the one with b's is its mirror, π less it.
        let exit = |phi: f64| {
            let (ux, uy) = (phi.cos(), phi.sin());
            let leave = |cx: f64| {
                let (dx, dy) = (cx, wy);
                let b = ux * dx + uy * dy;
                -b + (b * b - (dx * dx + dy * dy - rho * rho)).sqrt()
            };
            leave(wx).min(leave(-wx))
        };
        let first = wy.atan2(wx);
        let integrate = |n: usize, g: &dyn Fn(f64, f64) -> f64| {
            // ∫∫ g(s, φ) s ds dφ over T, φ split at the tip, s = s₁ − t².
            let mut total = 0.0;
            for (lo, hi) in [(first, PI / 2.0), (PI / 2.0, PI - first)] {
                total += gauss_fixed(
                    &mut |phi: f64| {
                        let s1 = exit(phi);
                        let top = (s1 - R).max(0.0).sqrt();
                        gauss_fixed(
                            &mut |t: f64| {
                                let s = s1 - t * t;
                                g(s, phi) * s * 2.0 * t
                            },
                            0.0,
                            top,
                            n,
                        )
                    },
                    lo,
                    hi,
                    n,
                );
            }
            total
        };
        let region = |n: usize| integrate(n, &|_, _| 1.0);
        let corner = |n: usize| {
            integrate(n, &|s: f64, phi: f64| {
                let (x, y) = (s * phi.cos(), yc + s * phi.sin());
                h((x + half).hypot(y))
            })
        };
        let arc = |n: usize| {
            gauss_fixed(
                &mut |t: f64| {
                    let r = rho - t * t;
                    let keep = 2.0
                        * ((r * r + 4.0 * half * half - rho * rho) / (4.0 * half * r))
                            .clamp(-1.0, 1.0)
                            .acos();
                    h(r) * r * keep * 2.0 * t
                },
                0.0,
                R.sqrt(),
                n,
            )
        };
        let taken = |n: usize| 2.0 * region(n) * height + 2.0 * arc(n) - 4.0 * corner(n);
        let (fine, coarse) = (taken(64), taken(48));
        assert!((fine - coarse).abs() < 1e-9, "{fine} {coarse}");
        let got = measure::volume(&body) - measure::volume(&out);
        assert!((got - fine).abs() < 1e-6, "{got} {fine}");
    }
}
