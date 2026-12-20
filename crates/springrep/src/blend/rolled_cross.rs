//! A fillet along a chain of edges that turns sharp corners, where some edge of it no constant
//! section sweeps: the rolling ball has no path round such a corner, so the chain is cut there
//! into tangent runs, each rolled alone as a solid of its own run on past its ends
//! ([`rolling::solid`]), and the runs cross past each corner as swept pieces do
//! ([`super::crossing_tool`]).
//!
//! Where the fillet adds material (its edges concave) each corner is a convex edge between the
//! two runs' walls, both planes, under the face the two share: an eave's corner, where the house
//! turns under its roof. Each run's piece stops on the plane of the other's wall, and the corner
//! is what both, run on past each other's walls, share there: what lies outside both balls. Where
//! the fillet takes material away (its edges convex), as round the rim of a tub's bottom whose
//! upright corners are sharp, each run is carried on past the corner into the air beyond the
//! other's wall, and the two are cut one after the other, leaving their crease.
//!
//! Behind its contacts each piece is closed off its faces ([`rolling::tool`]): inside the body
//! for a concave fillet, which takes that in when the piece is added, and outside it for a convex
//! one. That is checked of every piece before it is used.

use std::collections::BTreeSet;

use super::{
    Clip, Kind, Picked, Rims, SIDE_MARK, bend_between, clipped, faces_at, leaving, outward,
    rolling, run, shared_edges, sides_on_body,
};
use crate::{
    Error, Result, boolean,
    boolean::domain::Where,
    check,
    ctx::Ctx,
    geom::Surface,
    hash::HashMap,
    math::{Point3, Vec3},
    rays::{Rays, Side},
    topo::{Brep, FaceId, FaceName, VertexId},
};

fn unsupported<T>(why: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "a rolling-ball fillet along a chain that turns a sharp corner, {why}"
    )))
}

/// Two runs meeting at a sharp corner: the vertex, and each run with the end of it there.
struct Corner {
    vertex: VertexId,
    point: Point3,
    runs: [(usize, usize); 2],
}

/// The refusal where `what`, cut or joined past corner `c`, does not come out: the boolean's
/// reason after it.
fn crossing(c: &Corner, what: &str, e: Error) -> Error {
    let why = match e {
        Error::Unsupported(m) | Error::Numerical(m) | Error::InvalidInput(m) => m,
        Error::InvalidResult(ms) => ms.join("; "),
        other => return other,
    };
    Error::Unsupported(format!(
        "a rolling-ball fillet along a chain that turns a sharp corner, whose runs cross past \
         the corner at ({:.3}, {:.3}, {:.3}) but {what} does not come out: {why}",
        c.point.x, c.point.y, c.point.z
    ))
}

/// The blend along the picked edges `group` of `picked`, a chain that turns at least
/// one sharp corner, or none where it turns none or is not such a chain as this makes.
#[allow(clippy::too_many_arguments)]
pub(super) fn blend(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    group: &[usize],
    shape: rolling::Shape,
    kind: Kind,
    rim: Rims,
    feature: &str,
) -> Result<Option<Brep>> {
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
    // Runs: edges joined across the vertices where the chain goes straight on.
    let mut run_of: HashMap<usize, usize> = group.iter().map(|&i| (i, i)).collect();
    fn root(run_of: &HashMap<usize, usize>, mut i: usize) -> usize {
        while run_of[&i] != i {
            i = run_of[&i];
        }
        i
    }
    let mut sharp: Vec<(VertexId, [usize; 2])> = Vec::new();
    let mut vertices: Vec<VertexId> = at.keys().copied().collect();
    vertices.sort();
    for &v in &vertices {
        match at[&v][..] {
            [_] => {}
            [i, j] => {
                let (Some(a), Some(b)) = (
                    leaving(body, picked[i].edge, v),
                    leaving(body, picked[j].edge, v),
                ) else {
                    return Ok(None);
                };
                if (a + b).norm() > 0.1 {
                    sharp.push((v, [i, j]));
                } else {
                    let (ri, rj) = (root(&run_of, i), root(&run_of, j));
                    run_of.insert(ri, rj);
                }
            }
            _ => return Ok(None),
        }
    }
    if sharp.is_empty() {
        return Ok(None);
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
    let run_index = |i: usize| index[&root(&run_of, i)];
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
    let names_of = |i: usize| -> BTreeSet<FaceName> {
        picked[i]
            .pairs
            .iter()
            .map(|&p| kind.face_name(feature, p))
            .collect()
    };
    let Kind::Fillet { radius } = kind else {
        // Intersecting the two results keeps both cuts, but would lose a concave bevel's fill.
        let [a, b] = &runs[..] else {
            return Ok(None);
        };
        if concave
            || sharp.iter().any(|&(v, [i, j])| {
                faces_at(body, v).len() != 3 || bend_between(body, picked, (i, j), v) != Some(true)
            })
        {
            return Ok(None);
        }
        let bevel = |members: &[usize]| {
            let chain: Vec<_> = members.iter().map(|&i| picked[i].clone()).collect();
            let names: Vec<_> = members.iter().copied().map(names_of).collect();
            rolling::swept(ctx, body, &chain, shape, None, &names, &[], rim)
        };
        return boolean::twins::intersection_in(ctx, &bevel(a)?, &bevel(b)?).map(Some);
    };
    // Each corner: two runs sharing one face, their walls planes meeting at a convex edge there.
    let mut corners: Vec<Corner> = Vec::new();
    for &(v, [i, j]) in &sharp {
        let shared: Vec<FaceId> = picked[i]
            .faces
            .into_iter()
            .filter(|f| picked[j].faces.contains(f))
            .collect();
        let wall = |a: usize, b: usize| {
            picked[a]
                .faces
                .into_iter()
                .find(|f| !picked[b].faces.contains(f))
        };
        let plane = |f: Option<FaceId>| {
            f.is_some_and(|f| matches!(body.face(f).surface, Surface::Plane(_)))
        };
        let at_v = body.vertex(v).point;
        // A rim rolled after earlier rounds that cross in a crease, the crease running out
        // through the face the two share: no ball rolls over the crease, and the runs either
        // side meet past it at the angle between the rounds, far from square.
        if !concave
            && shared.len() == 1
            && faces_at(body, v).len() == 3
            && let (Some(a), Some(b)) = (wall(i, j), wall(j, i))
            && !plane(Some(a))
            && !plane(Some(b))
        {
            let cos = outward(body, a, at_v).dot(outward(body, b, at_v));
            return unsupported(&format!(
                "where the faces it runs on beside the corner at ({:.3}, {:.3}, {:.3}), earlier \
                 rounds, cross in a crease {:.1}° deep that runs out through the face the two \
                 share: closing that corner needs a patch tangent to the rounds there",
                at_v.x,
                at_v.y,
                at_v.z,
                cos.clamp(-1.0, 1.0).acos().to_degrees()
            ));
        }
        if shared.len() != 1
            || faces_at(body, v).len() != 3
            || !plane(wall(i, j))
            || !plane(wall(j, i))
            || bend_between(body, picked, (i, j), v) != Some(true)
        {
            return unsupported(&format!(
                "other than between plane walls meeting at a convex edge, at ({:.3}, {:.3}, {:.3})",
                body.vertex(v).point.x,
                body.vertex(v).point.y,
                body.vertex(v).point.z
            ));
        }
        corners.push(Corner {
            vertex: v,
            point: body.vertex(v).point,
            runs: [(run_index(i), i), (run_index(j), j)],
        });
    }
    let point = |v: VertexId| body.vertex(v).point;
    // The wall of picked edge `i` that `j` does not share, as its plane's point and outward normal.
    let wall_of = |i: usize, j: usize, at: Point3| -> (FaceId, Vec3) {
        let f = picked[i]
            .faces
            .into_iter()
            .find(|f| !picked[j].faces.contains(f))
            .expect("checked above");
        (f, outward(body, f, at))
    };
    // How wide a fillet of `radius` is on face `f` beside face `g` across picked edge `i` at `at`:
    // the strip a ball between two planes meeting at that angle takes.
    let width = |i: usize, at: Point3| {
        let [f, g] = picked[i].faces;
        let c = outward(body, f, at)
            .dot(outward(body, g, at))
            .clamp(-1.0, 1.0);
        radius * (0.5 * c.acos()).tan().min(4.0)
    };
    let lift = 0.1 * radius;

    // Each run made as a solid, run on past its ends far enough to cross its neighbours' strips.
    let mut blend_names: BTreeSet<FaceName> = BTreeSet::new();
    for &i in group {
        blend_names.extend(names_of(i));
    }
    let mut tools: Vec<Brep> = Vec::with_capacity(runs.len());
    let mut keeps: Vec<usize> = Vec::with_capacity(runs.len());
    for (r, members) in runs.iter().enumerate() {
        ctx.poll()?;
        let chain: Vec<Picked> = members.iter().map(|&i| picked[i].clone()).collect();
        let names: Vec<BTreeSet<FaceName>> = members.iter().map(|&i| names_of(i)).collect();
        // The side kept on its face: one plane all along, the one its neighbours do not share
        // where both are.
        let shared: BTreeSet<FaceId> = corners
            .iter()
            .flat_map(|c| {
                let [(ra, a), (rb, b)] = c.runs;
                let both: Vec<FaceId> = picked[a]
                    .faces
                    .into_iter()
                    .filter(|f| picked[b].faces.contains(f))
                    .collect();
                if ra == r || rb == r { both } else { Vec::new() }
            })
            .collect();
        let one_plane = |k: usize| {
            let f = chain[0].faces[k];
            chain.iter().all(|pk| pk.faces[k] == f)
                && matches!(body.face(f).surface, Surface::Plane(_))
        };
        let candidates: Vec<usize> = (0..2).filter(|&k| one_plane(k)).collect();
        let keep = match candidates[..] {
            [k] => k,
            [a, b] => {
                if shared.contains(&chain[0].faces[a]) {
                    b
                } else {
                    a
                }
            }
            _ => return unsupported("where a run has no plane face all along either side"),
        };
        // Past each end, across the other's strip, square to its wall or not.
        let mut far = 0.0f64;
        for c in &corners {
            for (side, &(rr, i)) in c.runs.iter().enumerate() {
                if rr != r {
                    continue;
                }
                let (_, j) = c.runs[1 - side];
                let v = c.vertex;
                let at = point(v);
                let (_, n) = wall_of(j, i, at);
                let along = leaving(body, picked[i].edge, v).expect("checked above");
                let sine = along.dot(n).abs().max(0.2);
                far = far.max((width(j, at) + 2.0 * lift) / sine);
            }
        }
        for &i in members {
            let e = body.edge(picked[i].edge);
            for v in [e.start, e.end] {
                if at[&v].len() == 1 {
                    far = far.max(2.0 * (width(i, point(v)) + 2.0 * lift));
                }
            }
        }
        let spec = rolling::tool::Spec {
            run: far + 0.25 * radius,
            run_at: Vec::new(),
            keep: Some(keep),
            lift,
            join: true,
            own_past: false,
            against: Vec::new(),
            found: None,
        };
        let tool = rolling::solid(ctx, body, &chain, radius, &names, &[], &spec, rim)?;
        tools.push(tool);
        keeps.push(keep);
    }

    // The box a clip cuts within: about the whole of every run.
    let mut bb = crate::math::Aabb::EMPTY;
    for t in &tools {
        for f in t.face_ids() {
            let fb = crate::measure::face_box(t, f);
            bb.add(fb.min);
            bb.add(fb.max);
        }
    }
    let reach = 2.0 * (bb.max - bb.min).norm();
    let clip = |tool: &Brep, origin: Point3, keep: Vec3| {
        clipped(tool, &Clip::Plane { origin, keep }, origin, reach, feature)
    };
    // Each run's piece: cut at a free end by its end face's plane, keeping the side its edge lies
    // on (the face may stand across the edge as well as fall away behind it), and where it adds
    // material at each corner by the other's wall.
    let mut pieces: Vec<Brep> = Vec::with_capacity(runs.len());
    for (r, members) in runs.iter().enumerate() {
        let mut piece = tools[r].clone();
        for &i in members {
            let e = body.edge(picked[i].edge);
            for v in [e.start, e.end] {
                if at[&v].len() != 1 {
                    continue;
                }
                let others: Vec<FaceId> = faces_at(body, v)
                    .into_iter()
                    .filter(|f| !picked[i].faces.contains(f))
                    .collect();
                let [f] = others[..] else {
                    return unsupported("ending where more than one other face meets it");
                };
                if !matches!(body.face(f).surface, Surface::Plane(_)) {
                    return unsupported("ending on a face that is no plane");
                }
                let at_v = point(v);
                let n = outward(body, f, at_v);
                let back = leaving(body, picked[i].edge, v).expect("checked above");
                piece = clip(&piece, at_v, if back.dot(n) > 0.0 { n } else { -n })?;
            }
        }
        if concave {
            for c in &corners {
                for (side, &(rr, i)) in c.runs.iter().enumerate() {
                    if rr != r {
                        continue;
                    }
                    let (_, j) = c.runs[1 - side];
                    let at_v = point(c.vertex);
                    let (_, n) = wall_of(j, i, at_v);
                    piece = clip(&piece, at_v, -n).map_err(|e| crossing(c, "its piece", e))?;
                }
            }
        }
        pieces.push(piece);
    }
    // What each two runs that add material share past their corner joins the first of them,
    // which it meets face to face on the other's wall.
    if concave {
        for c in &corners {
            ctx.poll()?;
            let [(ra, a), (rb, b)] = c.runs;
            let at_v = point(c.vertex);
            let (_, na) = wall_of(a, b, at_v);
            let (_, nb) = wall_of(b, a, at_v);
            // The same solid three ways: both runs cut back to past the other's wall and then
            // intersected, or one of them cut first and the other's plane cut from what the two
            // share. Where the faces of the two runs meet nearly along a cut, one way can leave
            // an edge a rounding too short that another does not; the first that comes out is
            // taken.
            let inter = |x: &Brep, y: &Brep| boolean::boolean(x, y, boolean::Op::Intersection);
            let ways: [&dyn Fn() -> Result<Brep>; 3] = [
                &|| inter(&clip(&tools[ra], at_v, nb)?, &clip(&tools[rb], at_v, na)?),
                &|| clip(&inter(&clip(&tools[ra], at_v, nb)?, &tools[rb])?, at_v, na),
                &|| clip(&inter(&tools[ra], &clip(&tools[rb], at_v, na)?)?, at_v, nb),
            ];
            let mut corner = Err(Error::Canceled);
            for way in ways {
                ctx.poll()?;
                corner = way();
                if corner.is_ok() {
                    break;
                }
            }
            let corner = corner.map_err(|e| crossing(c, "what the two share", e))?;
            let facts = shared_edges(&pieces[ra], &corner);
            pieces[ra] = boolean::boolean_in(ctx, &pieces[ra], &corner, boolean::Op::Union, &facts)
                .map_err(|e| crossing(c, "the corner joined to its piece", e))?;
        }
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
    // The kept side lies on its face of the body; every other face but the blend's is cut away.
    let first_of: Vec<usize> = runs.iter().map(|m| m[0]).collect();
    let pieces: Vec<Brep> = pieces
        .into_iter()
        .enumerate()
        .map(|(r, mut piece)| {
            for f in piece.face_ids().collect::<Vec<_>>() {
                let names = &piece.face(f).names;
                let kept = names
                    .iter()
                    .any(|n| n.feature == rolling::tool::MARK && n.face == "keep");
                let blend = !names.is_empty() && names.iter().all(|n| blend_names.contains(n));
                piece.face_mut(f).names = if kept {
                    BTreeSet::from([FaceName::new(
                        SIDE_MARK,
                        format!("{}_{}", first_of[r], keeps[r]),
                    )])
                } else if blend {
                    names.clone()
                } else {
                    BTreeSet::new()
                };
            }
            piece
        })
        .collect();
    let mut out = body.clone();
    for tool in pieces {
        ctx.poll()?;
        let (tool, mut facts) = sides_on_body(tool, body, picked, &out);
        // Its contacts lie on the faces of the body they touch.
        let touching = shared_edges(&out, &tool);
        facts.on_face.extend(touching.on_face);
        let op = if concave {
            boolean::Op::Union
        } else {
            boolean::Op::Difference
        };
        out = boolean::boolean_in(ctx, &out, &tool, op, &facts).map_err(|e| match e {
            Error::Canceled => e,
            e => Error::Unsupported(format!(
                "a rolling-ball fillet along a chain that turns a sharp corner, whose piece does \
                 not join the body: {e}"
            )),
        })?;
    }
    let problems = check::check(&out);
    if !problems.is_empty() {
        return unsupported(&format!("whose result does not check: {}", problems[0]));
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use crate::{
        blend::{fillet, force_rolling},
        check,
        geom::Surface,
        math::{Frame, Vec3},
        measure,
        primitive::block,
        topo::Brep,
    };

    fn boxed(lo: [f64; 3], size: [f64; 3], name: &str) -> Brep {
        let at = Frame::new(Vec3::new(lo[0], lo[1], lo[2]), Vec3::Z, Vec3::X).unwrap();
        block(&at, Vec3::new(size[0], size[1], size[2]), name).unwrap()
    }

    /// Every face of `feature` is a round's: a spline surface, or the cylinder or torus a rolled
    /// piece is outright where its section is the same all along.
    fn rolled(b: &Brep, feature: &str) -> bool {
        b.face_ids()
            .filter(|&f| b.face(f).names.iter().any(|n| n.feature == feature))
            .all(|f| {
                matches!(
                    b.face(f).surface,
                    Surface::Nurbs(_) | Surface::Cylinder(_) | Surface::Torus(_)
                )
            })
    }

    #[test]
    fn rolled_rims_crease_at_a_block_s_upright_corners_as_swept_ones() {
        // The rim round a block's top, rolled though a section sweeps each edge: at each upright
        // corner, sharp, each round runs on past the next wall into the air and the two are cut
        // one after the other, leaving their crease. Each takes the section's square less a
        // quarter disk along its whole edge, and at each corner the two share what both take,
        // R³(5/3 − π/2).
        let body = boxed([0.0, 0.0, 0.0], [6.0, 4.0, 3.0], "b");
        let r = 0.5;
        let pairs = [
            ("b.end", "b.u_min"),
            ("b.end", "b.u_max"),
            ("b.end", "b.v_min"),
            ("b.end", "b.v_max"),
        ];
        force_rolling(true);
        let out = fillet(&body, &pairs, r, "rim");
        force_rolling(false);
        let out = out.unwrap();
        assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
        assert!(rolled(&out, "rim"));
        let taken = measure::volume(&body) - measure::volume(&out);
        let expected =
            r * r * (1.0 - PI / 4.0) * 2.0 * (6.0 + 4.0) - 4.0 * r.powi(3) * (5.0 / 3.0 - PI / 2.0);
        assert!((taken - expected).abs() < 1e-6, "{taken} {expected}");
    }

    #[test]
    fn a_rim_rolled_round_a_rounded_inner_corner_creases_at_the_sharp_outer_ones() {
        // An L-shaped block, its inner upright corner rounded 1 first, then the whole rim of its
        // foot rounded 0.5, rolled: one closed chain that runs on smoothly round the inner
        // corner's round and turns five sharp outer corners, as a tub's foot whose inner corners
        // are rounded before its rim. Along each straight edge the rim takes the section, a
        // square of side r less a quarter disk; round the inner round, the same section turned a
        // quarter turn about the round's axis, which by Pappus's centroid theorem takes the
        // section's area times the path of its centroid, 1 + ū from the axis, ū the centroid's
        // depth into the wall, (∫u dA)/A = r(5/6 − π/4)/(1 − π/4); at each sharp corner the two
        // rims share r³(5/3 − π/2), taken once.
        let pts = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 4.0),
            (4.0, 4.0),
            (4.0, 10.0),
            (0.0, 10.0),
        ]
        .map(|(x, y)| crate::math::Vec2::new(x, y));
        let names = ["a", "b", "c", "d", "e", "f"];
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = crate::sweep::extrude(
            &crate::profile::Profile::polygon(&pts, &names),
            &at,
            5.0,
            "l",
        )
        .unwrap();
        let body = fillet(&body, &[("l.c", "l.d")], 1.0, "inner").unwrap();
        let r = 0.5;
        let pairs: Vec<(&str, &str)> = ["l.a", "l.b", "l.c", "l.d", "l.e", "l.f", "inner.round_0"]
            .into_iter()
            .map(|w| ("l.start", w))
            .collect();
        force_rolling(true);
        let out = fillet(&body, &pairs, r, "rim");
        force_rolling(false);
        let out = out.unwrap();
        assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
        assert!(rolled(&out, "rim"));
        let taken = measure::volume(&body) - measure::volume(&out);
        let area = r * r * (1.0 - PI / 4.0);
        let depth = r * (5.0 / 6.0 - PI / 4.0) / (1.0 - PI / 4.0);
        // The straight edges, the inner corner's round taking 1 from each of its walls.
        let straight = 10.0 + 4.0 + 5.0 + 5.0 + 4.0 + 10.0;
        let expected = area * straight + PI / 2.0 * area * (1.0 + depth)
            - 5.0 * r.powi(3) * (5.0 / 3.0 - PI / 2.0);
        assert!((taken - expected).abs() < 1e-6, "{taken} {expected}");
    }

    #[test]
    fn a_rolled_rim_ends_where_the_next_wall_stands_across_its_edge() {
        // An L-shaped block's top rim rounded along two of its sides, rolled: the two crease at
        // the convex corner between them, and each runs out to a wall at its other end, one past
        // a convex corner, the other into the inner corner, where the next wall stands across the
        // edge, on the edge's side of it, and the piece keeps that side. Each takes the section,
        // a square of side r less a quarter disk, along its whole edge, and at the corner the two
        // share r³(5/3 − π/2), taken once.
        let pts = [
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 4.0),
            (4.0, 4.0),
            (4.0, 10.0),
            (0.0, 10.0),
        ]
        .map(|(x, y)| crate::math::Vec2::new(x, y));
        let names = ["a", "b", "c", "d", "e", "f"];
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = crate::sweep::extrude(
            &crate::profile::Profile::polygon(&pts, &names),
            &at,
            5.0,
            "l",
        )
        .unwrap();
        let r = 0.5;
        force_rolling(true);
        let out = fillet(&body, &[("l.end", "l.b"), ("l.end", "l.c")], r, "rim");
        force_rolling(false);
        let out = out.unwrap();
        assert!(check::check(&out).is_empty(), "{:?}", check::check(&out));
        assert!(rolled(&out, "rim"));
        let taken = measure::volume(&body) - measure::volume(&out);
        let expected = r * r * (1.0 - PI / 4.0) * (4.0 + 6.0) - r.powi(3) * (5.0 / 3.0 - PI / 2.0);
        assert!((taken - expected).abs() < 1e-6, "{taken} {expected}");
    }
}
