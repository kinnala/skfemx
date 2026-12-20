//! A concave root that ends on the round of a neighbouring wall. A straight
//! piece can be cut directly by the earlier round's meridian. A fitted round
//! between two cylinders is instead run again, over the new round.
use super::*;
use crate::boolean::twins::{intersection_in, union_in};

pub(super) fn blend(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    kind: Kind,
    rims: Rims,
    feature: &str,
) -> Result<Option<Brep>> {
    let Kind::Fillet { radius } = kind else {
        return Ok(None);
    };
    if picked.iter().any(|pk| {
        pk.faces
            .iter()
            .any(|&f| matches!(body.face(f).surface, Surface::Cylinder(_)))
    }) {
        if picked.iter().any(|pk| {
            pk.pairs != picked[0].pairs
                || !matches!(
                    pk.faces.map(|f| &body.face(f).surface),
                    [Surface::Plane(_), Surface::Cylinder(_)]
                        | [Surface::Cylinder(_), Surface::Plane(_)]
                )
        }) {
            return Ok(None);
        }
        return rolled(ctx, body, picked, radius, rims, feature);
    }
    // The straight builder cuts each piece independently. It cannot
    // supply a swept patch between two picks at a sharp upright.
    if rims.corner_other == CornerOther::Sweep
        && picked_at_vertices(body, picked)
            .into_iter()
            .any(|(v, links)| {
                links.iter().enumerate().any(|(k, &i)| {
                    links[k + 1..]
                        .iter()
                        .any(|&j| bend_between(body, picked, (i, j), v) == Some(true))
                })
            })
    {
        return Ok(None);
    }
    straight(ctx, body, picked, radius, feature)
}

/// The earlier torus runs from the common plane to a cylinder normal to it.
/// Turn that meridian with the material inside it, so the two fills overlap
/// only up to the crease they would make if rounded in the same call.
fn straight(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    radius: f64,
    feature: &str,
) -> Result<Option<Brep>> {
    let kind = Kind::Fillet { radius };
    let mut result = body.clone();
    for pk in picked {
        let Ok(s) = section(body, pk) else {
            return Ok(None);
        };
        if s.convex
            || !matches!(s.path, Path::Prism { .. })
            || !pk
                .faces
                .iter()
                .all(|&f| matches!(body.face(f).surface, Surface::Plane(_)))
        {
            return Ok(None);
        }
        let o = outline(&s, kind)?;
        let edge = body.edge(pk.edge);
        let mut wall = None;
        for v in [edge.start, edge.end] {
            let other: Vec<_> = faces_at(body, v)
                .into_iter()
                .filter(|f| !pk.faces.contains(f))
                .collect();
            let [f] = other[..] else { return Ok(None) };
            match &body.face(f).surface {
                Surface::Torus(t) if wall.is_none() => wall = Some((f, t, v)),
                Surface::Plane(_) if free_end(body, pk, &o, v)? == End::Exact => {}
                _ => return Ok(None),
            }
        }
        let Some((face, t, v)) = wall else {
            return Ok(None);
        };
        let Some(round) = round_of(body, face) else {
            return Ok(None);
        };
        let Some(base) = pk
            .faces
            .into_iter()
            .find(|&f| round.between.contains(&body.face(f).names))
        else {
            return Ok(None);
        };
        let at = body.vertex(v).point;
        let up = outward(body, base, at);
        let origin = t.frame.origin - up * t.minor;
        if !parallel(up, t.frame.z)
            || (at - origin).dot(up).abs() > tol::LINEAR
            || t.major <= t.minor
        {
            return Ok(None);
        }
        let r = t.major - t.minor;
        let radial = at - origin;
        if (radial.norm() - t.major).abs() > tol::LINEAR
            || !leaving(body, pk.edge, v).is_some_and(|d| d.dot(radial) < 0.)
            || !body.face_ids().any(|g| {
                round.between.contains(&body.face(g).names)
                    && matches!(&body.face(g).surface,Surface::Cylinder(c) if parallel(c.frame.z,up)
                    && (c.frame.origin-origin).cross(up).norm()<=tol::LINEAR
                    && (c.radius-r).abs()<=tol::LINEAR)
            })
        {
            return Ok(None);
        }
        let across = radial / t.major;
        let frame = Frame::new(origin, across.cross(up), across)?;
        let h = 2. * (radius + t.minor);
        let (a, b, c, d, e) = (
            Vec2::ZERO,
            Vec2::new(t.major, 0.),
            Vec2::new(r, t.minor),
            Vec2::new(r, h),
            Vec2::new(0., h),
        );
        let profile = Profile::outline(vec![
            line(a, b, "floor"),
            arc(Vec2::new(t.major, t.minor), t.minor, b, c, "round"),
            line(c, d, "wall"),
            line(d, e, "lid"),
            line(e, a, "axis"),
        ]);
        let mut stop = sweep::revolve(&profile, &frame, origin, up, TAU, feature)?;
        stop.rename_faces(|n| {
            if n.face == "round" {
                body.face(face).names.clone()
            } else if n.face == "lid" {
                BTreeSet::from([FaceName::new("\u{1}limit", "lid")])
            } else {
                BTreeSet::new()
            }
        });
        let names = pk
            .pairs
            .iter()
            .map(|&i| kind.face_name(feature, i))
            .collect();
        let tool = renamed(
            piece(&s, &o, [End::Exact; 2], [0.; 2], feature)?,
            "blend",
            &names,
        );
        let tool = intersection_in(ctx, &tool, &stop)?;
        if tool.solid_ids().count() != 1
            || tool
                .face_ids()
                .any(|f| tool.face(f).names.iter().any(|n| n.feature == "\u{1}limit"))
        {
            return Ok(None);
        }
        result = union_in(ctx, &result, &tool)?;
    }
    Ok(Some(result))
}

/// Recognise an earlier rolling-ball patch by its circular sections and both
/// contact rails. The rails may extend past the trimmed ends of the face.
fn supports(body: &Brep, f: FaceId, r: f64) -> Option<[FaceId; 2]> {
    let Surface::Nurbs(s) = &body.face(f).surface else {
        return None;
    };
    if s.degrees().1 != 2 || s.weights().is_none() {
        return None;
    }
    let ((lo, hi), (a, b)) = s.domain();
    let mut rails = [Vec::new(), Vec::new()];
    for i in 0..=8 {
        let u = lo + (hi - lo) * i as f64 / 8.;
        let (p, q) = (s.eval(u, a), s.eval(u, b));
        let c = rolled_mixed::circumcentre(p, s.eval(u, a.midpoint(b)), q)?;
        if (c.dist(p) - r).abs() > tol::LINEAR {
            return None;
        }
        rails[0].push((p, c));
        rails[1].push((q, c));
    }
    let on = |rail: Vec<(Point3, Point3)>| {
        body.face_ids().find(|&g| {
            let Surface::Cylinder(c) = &body.face(g).surface else {
                return false;
            };
            rail.iter().all(|&(p, o)| {
                let d = p - c.frame.origin;
                let v = d - c.frame.z * d.dot(c.frame.z);
                (v.norm() - c.radius).abs() < tol::LINEAR
                    && (p + v * (r / c.radius)).dist(o) < tol::LINEAR
            })
        })
    };
    let [a, b] = rails.map(on);
    Some([a?, b?])
}

/// Restore the sharp edge between the cylinders only under the fitted
/// patches reached from the picks. The part of each box outside both
/// cylinders removes the fill. No box face may survive on the body.
fn rolled(
    ctx: &Ctx,
    body: &Brep,
    picked: &[Picked],
    r: f64,
    rims: Rims,
    feature: &str,
) -> Result<Option<Brep>> {
    use crate::boolean::twins::difference_in;
    let mut patches = BTreeSet::new();
    for (v, links) in picked_at_vertices(body, picked) {
        if let [i] = links[..] {
            let pk = &picked[i];
            let other: Vec<_> = faces_at(body, v)
                .into_iter()
                .filter(|f| !pk.faces.contains(f))
                .collect();
            if let [f] = other[..]
                && matches!(body.face(f).surface, Surface::Nurbs(_))
            {
                patches.insert(f);
            }
        }
    }
    let Some(&seed) = patches.first() else {
        return Ok(None);
    };
    let Some(pair) = supports(body, seed, r) else {
        return Ok(None);
    };
    let same = |a, b| boolean::same_domain(&body.face(a).surface, &body.face(b).surface);
    let fits = |f| {
        supports(body, f, r).is_some_and(|fs| fs.iter().all(|&g| pair.iter().any(|&h| same(g, h))))
    };
    if !patches.iter().copied().all(fits) {
        return Ok(None);
    }
    // Take each connected patch out in one cut. Cutting its pieces one at
    // a time would split the recovered edge at artificial box boundaries.
    let mut bounds = Vec::new();
    let mut seen = BTreeSet::new();
    for start in patches.clone() {
        if !seen.insert(start) {
            continue;
        }
        let mut bb = crate::measure::face_bbox(body, start);
        let mut todo = vec![start];
        while let Some(f) = todo.pop() {
            for &l in &body.face(f).loops {
                for &c in &body.lp(l).coedges {
                    if let Some(g) = run::across(body, c)
                        && !seen.contains(&g)
                        && fits(g)
                        && run::tangent(body, c)
                    {
                        patches.insert(g);
                        seen.insert(g);
                        let other = crate::measure::face_bbox(body, g);
                        bb.add(other.min);
                        bb.add(other.max);
                        todo.push(g);
                    }
                }
            }
        }
        bounds.push(bb);
    }
    let mut bare = body.clone();
    let span = crate::measure::bbox(body).diagonal() * 2.;
    for bb in bounds {
        let pad = Vec3::new(r, r, r) * 0.2;
        let mut tool = crate::primitive::block(
            &Frame::WORLD.translated(bb.min - pad),
            bb.max - bb.min + pad * 2.,
            "\u{1}limit",
        )?;
        for g in pair {
            let Surface::Cylinder(c) = &body.face(g).surface else {
                unreachable!()
            };
            if c.frame.origin.dist(bb.center()) + bb.diagonal() + r >= span {
                return Ok(None);
            }
            let frame = c.frame.translated(-c.frame.z * span);
            let mut solid =
                crate::primitive::cylinder(&frame, c.radius, 2. * span, "\u{1}support")?;
            solid.rename_faces(|_| body.face(g).names.clone());
            tool = difference_in(ctx, &tool, &solid)?;
        }
        bare = difference_in(ctx, &bare, &tool)?;
    }
    if bare
        .face_ids()
        .any(|f| bare.face(f).names.iter().any(|n| n.feature == "\u{1}limit"))
    {
        return Ok(None);
    }
    if patches
        .iter()
        .any(|&p| body.face(p).names != body.face(seed).names)
    {
        return Ok(None);
    }
    let between = |b: &Brep, fs: [FaceId; 2]| {
        b.edge_ids()
            .filter(|&e| {
                let uses = b.edge_uses(e);
                uses.len() == 2
                    && fs.iter().all(|&f| {
                        uses.iter().any(|&c| {
                            boolean::same_domain(
                                &body.face(f).surface,
                                &b.face(b.coedge_face(c)).surface,
                            )
                        })
                    })
            })
            .collect::<Vec<_>>()
    };
    let mut edges = BTreeSet::new();
    for pk in picked {
        edges.extend(between(&bare, pk.faces));
    }
    if edges.len() != picked.len() || !between(body, pair).is_empty() {
        return Ok(None);
    }
    let names: BTreeSet<_> = picked[0]
        .pairs
        .iter()
        .map(|&i| Kind::Fillet { radius: r }.face_name(feature, i))
        .collect();
    let old = &body.face(seed).names;
    let first = picked[0].faces;
    let Some(hub) = first
        .into_iter()
        .find(|&f| pair.iter().any(|&g| same(f, g)))
    else {
        return Ok(None);
    };
    let Surface::Cylinder(cyl) = &body.face(hub).surface else {
        return Ok(None);
    };
    let Some(flat) = first
        .into_iter()
        .find(|&f| matches!(body.face(f).surface, Surface::Plane(_)))
    else {
        return Ok(None);
    };
    let up = outward(
        body,
        flat,
        body.vertex(body.edge(picked[0].edge).start).point,
    );
    if parallel(up, cyl.frame.z) {
        let mut walls = BTreeSet::new();
        for &f in &patches {
            for &l in &body.face(f).loops {
                for &c in &body.lp(l).coedges {
                    if let Some(g) = run::across(body, c)
                        && matches!(&body.face(g).surface,Surface::Cylinder(c) if (c.radius-r).abs()<tol::LINEAR && parallel(c.frame.z,up))
                    {
                        walls.insert(g);
                    }
                }
            }
        }
        if !walls.is_empty() {
            return together(
                ctx,
                &bare,
                &Joint {
                    rims,
                    body,
                    hub,
                    flat,
                    pair,
                    up,
                    walls,
                    r,
                    old,
                    names,
                },
            );
        }
    }
    let round = |body: &Brep, edges: &[EdgeId], feature: &str| {
        blend_edges(
            ctx,
            body,
            edges,
            CHAIN_ANGLE,
            (rims, Corner::Either),
            Kind::Fillet { radius: r },
            feature,
        )
    };
    let mut out = round(&bare, &edges.into_iter().collect::<Vec<_>>(), "\u{1}fresh")?;
    restore(&mut out, "\u{1}fresh", &names);
    let again = between(&out, pair);
    if again.is_empty() {
        return Ok(None);
    }
    let mut result = round(&out, &again, "\u{1}again")?;
    restore(&mut result, "\u{1}again", old);
    Ok(Some(result))
}

fn restore(out: &mut Brep, mark: &str, names: &BTreeSet<FaceName>) {
    out.rename_faces(|n| {
        if n.feature != mark {
            BTreeSet::from([n.clone()])
        } else if n.face.starts_with("round_") {
            names.clone()
        } else {
            BTreeSet::new()
        }
    });
}

struct Joint<'a> {
    rims: Rims,
    body: &'a Brep,
    hub: FaceId,
    flat: FaceId,
    pair: [FaceId; 2],
    up: Vec3,
    walls: BTreeSet<FaceId>,
    r: f64,
    old: &'a BTreeSet<FaceName>,
    names: BTreeSet<FaceName>,
}

/// A rolled root already crossing earlier straight roots cannot be rolled
/// again across those and the turned root together. Split across the common
/// straight stretch, restore the sharp walls above it, and make the three
/// sets in one call. The lower part retains the feet of the straight rounds.
fn together(ctx: &Ctx, bare: &Brep, j: &Joint) -> Result<Option<Brep>> {
    use crate::boolean::twins::difference_in;
    let Joint {
        rims,
        body,
        hub,
        flat,
        pair,
        up,
        ref walls,
        r,
        old,
        ref names,
    } = *j;
    let Surface::Cylinder(cyl) = &body.face(hub).surface else {
        return Ok(None);
    };
    let same = |a, b| boolean::same_domain(&body.face(a).surface, &body.face(b).surface);
    let Some(&wall) = walls.first() else {
        return Ok(None);
    };
    if walls
        .iter()
        .any(|&g| body.face(g).names != body.face(wall).names)
    {
        return Ok(None);
    }
    let mut low = f64::NEG_INFINITY;
    let mut high = f64::INFINITY;
    let mut sides = BTreeSet::new();
    for &g in walls {
        let mut bottom = f64::INFINITY;
        let mut top = f64::NEG_INFINITY;
        for &l in &body.face(g).loops {
            for &c in &body.lp(l).coedges {
                let z = body.vertex(body.coedge_start(c)).point.dot(up);
                bottom = bottom.min(z);
                top = top.max(z);
                if let Some(h) = run::across(body, c)
                    && matches!(body.face(h).surface, Surface::Plane(_))
                    && run::tangent(body, c)
                {
                    sides.insert(h);
                }
            }
        }
        low = low.max(bottom);
        high = high.min(top);
    }
    if sides.is_empty() || low >= high {
        return Ok(None);
    }
    let mut cut = boolean::half_space(bare, up * low.midpoint(high), up)?;
    cut.rename_faces(|_| [FaceName::new("\u{1}limit", "split")]);
    let mut upper = intersection_in(ctx, bare, &cut)?;
    let lower = difference_in(ctx, bare, &cut)?;
    let mut done = Vec::new();
    for &f in &sides {
        if done.iter().any(|&g| same(f, g)) {
            continue;
        }
        done.push(f);
        let Surface::Plane(p) = &body.face(f).surface else {
            unreachable!()
        };
        let mut excess =
            boolean::half_space(&upper, p.frame.origin, outward(body, f, p.frame.origin))?;
        excess.rename_faces(|_| body.face(f).names.clone());
        let span = crate::measure::bbox(&upper).diagonal()
            + cyl.frame.origin.dist(crate::measure::bbox(&upper).center());
        let mut barrel = crate::primitive::cylinder(
            &cyl.frame.translated(-cyl.frame.z * span),
            cyl.radius,
            2. * span,
            "support",
        )?;
        barrel.rename_faces(|_| body.face(hub).names.clone());
        let tool = difference_in(ctx, &excess, &barrel)?;
        // The part beyond the plane and outside the hub may only
        // contain the old fills, not another projecting feature.
        let lost = intersection_in(ctx, &upper, &tool)?;
        for solid in lost.solid_ids() {
            let bb = crate::measure::solid_bbox(&lost, solid);
            if !walls.iter().any(|&w| {
                let bound = crate::measure::face_bbox(body, w);
                [Vec3::X, Vec3::Y, Vec3::Z].iter().all(|&d| {
                    (bb.min - bound.min).dot(d) >= -tol::LINEAR
                        && (bb.max - bound.max).dot(d) <= tol::LINEAR
                })
            }) {
                return Ok(None);
            }
        }
        upper = difference_in(ctx, &upper, &tool)?;
    }
    let role = |f| {
        if same(f, hub) {
            Some("hub")
        } else if same(f, flat) {
            Some("flat")
        } else if pair.iter().any(|&g| same(f, g)) {
            Some("arc")
        } else if sides.iter().any(|&g| same(f, g)) {
            Some("side")
        } else {
            None
        }
    };
    for f in upper.face_ids().collect::<Vec<_>>() {
        if let Some(key) = body.face_ids().find_map(|g| {
            role(g).filter(|_| boolean::same_domain(&body.face(g).surface, &upper.face(f).surface))
        }) {
            upper
                .face_mut(f)
                .names
                .insert(FaceName::new("\u{1}old", key));
        }
    }
    let pairs = by_surface(&[
        ("\u{1}old.hub", "\u{1}old.side"),
        ("\u{1}old.hub", "\u{1}old.arc"),
        ("\u{1}old.hub", "\u{1}old.flat"),
    ]);
    let mut new = fillet_named_in(
        ctx,
        &upper,
        Pairs(&pairs, CHAIN_ANGLE, rims, Corner::Either),
        r,
        "\u{1}joint",
    )?;
    new.rename_faces(|name| {
        if name.feature == "\u{1}old" {
            return BTreeSet::new();
        }
        if name.feature != "\u{1}joint" {
            return BTreeSet::from([name.clone()]);
        }
        if name.face == "round_0" {
            body.face(wall).names.clone()
        } else if name.face == "round_1" {
            old.clone()
        } else {
            names.clone()
        }
    });
    let out = union_in(ctx, &lower, &new)?;
    if out
        .face_ids()
        .any(|f| out.face(f).names.iter().any(|n| n.feature == "\u{1}limit"))
    {
        return Ok(None);
    }
    Ok(Some(out))
}
