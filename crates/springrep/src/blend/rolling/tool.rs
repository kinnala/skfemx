//! A rolling-ball fillet's piece as a solid of its own, run on square past both ends of its chain,
//! for a fillet whose pieces cross past a sharp corner where its chain turns: no ball rolls round
//! that corner, so each piece is made alone, and the pieces and what they share past the corner
//! are cut from each other and joined to the body by booleans, as swept pieces are.
//!
//! In each section the solid is the ball's arc between its contacts, closed behind them: on the
//! side `keep`, whose face is one plane, along that plane from the contact past the chain's
//! point; on the other side, carried a little way off the face from the contact, away from the
//! ball, and straight across to the first. Where neither side's face is a plane, both contacts
//! are carried off their faces so, and the section closes through a point the same way behind the
//! chain's ([`lifted`]): a piece rolled over a round made earlier (`over_rounds`). The faces
//! there are no part of the blend: past a concave edge they lie inside the body, which takes them
//! in when the piece is added, and past a convex one outside it, where cutting the piece takes
//! nothing. The faces along the chain are the fitted segments' own blend surfaces and contact
//! curves, each closing face a ruled surface on the same knots, and the two ends are the sections
//! there, which lie in planes.
//!
//! A segment whose section is the same all along, moved along a line or turned about an axis, is
//! built outright ([`exact`]): its blend face the cylinder
//! or torus ([`super::piece`]), its contacts lines or circles, and the faces behind them what a
//! straight line sweeps so, planes along a line, and about an axis a plane, a cylinder or a cone
//! ([`about_axis`]). Nothing of it is fitted, so it touches its faces exactly, as the round a
//! section sweeps there does. So it is in a piece closed off both its faces too ([`lifted`]).

use std::collections::BTreeSet;

use super::{
    Ring, Roll, Section, Segment,
    piece::{Exact, Piece},
    unsupported,
};
use crate::{
    Result, check,
    ctx::Ctx,
    geom::{BSpline, Cone, Curve, Cylinder, Line, NurbsSurface, Plane, Sphere, Surface},
    math::{Frame, Point3, Vec2, Vec3},
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceName, PCurve, VertexId},
};

/// The feature a piece's faces behind its contacts are named by: `keep` for the side on its plane
/// face, `behind` for every other.
pub(in crate::blend) const MARK: &str = "#rolled";

/// How a piece is made as a solid.
#[derive(Clone, Debug)]
pub(in crate::blend) struct Spec {
    /// How far past each end of its chain the piece runs on, along the chain continued.
    pub run: f64,
    /// How far it runs on past the chain's end at each of these vertices, in place of `run`.
    pub run_at: Vec<(VertexId, f64)>,
    /// The side whose face, one plane all along, the piece's side lies on; none where neither
    /// side's face is, and the piece is closed off both its faces ([`lifted`]).
    pub keep: Option<usize>,
    /// How far the piece is carried past its faces behind its contacts.
    pub lift: f64,
    /// Whether the piece may run on through its chain's tangent vertices as one face, as a
    /// blend sewn into the body does ([`super::Stretch`]), or is cut at each.
    pub join: bool,
    /// Whether past its chain's ends the ball rolls on the end links' own two surfaces
    /// continued, whatever faces of the body lie there, as where the piece runs on past a corner
    /// into the air ([`super::super::rolled_mixed`]).
    pub own_past: bool,
    /// Cylinders the caller will cut the piece by, whose meetings with the rolled surface are
    /// found into [`Spec::found`].
    pub against: Vec<crate::geom::Cylinder>,
    /// Where set, what a caller that cuts the piece back takes from the roll's own sections
    /// rather than from a trace across the fitted surface ([`Rolled`]).
    pub found: Option<Found>,
}

/// Which curves the caller needs from the roll and where to put them.
#[derive(Clone, Debug)]
pub(in crate::blend) struct Found {
    /// Fit the end trims as well as the creases against the requested cylinders.
    pub ends: bool,
    pub curves: std::rc::Rc<std::cell::RefCell<Rolled>>,
}

/// Curves found from a piece's roll, each to [`super::FIT`] of the linear tolerance, for a caller
/// that cuts the piece back by the faces they lie on.
#[derive(Clone, Debug, Default)]
pub(in crate::blend) struct Rolled {
    /// At each end of the chain, its vertex and the curve along which a blend sewn into the body
    /// would end on the one other face there, found as such a blend's is: the piece runs on square
    /// past its ends. None for an end that cannot be made so.
    pub ends: Vec<(crate::topo::VertexId, crate::geom::BSpline)>,
    /// For each of [`Spec::against`], the branches along which the rolled surface meets it; none
    /// where they cannot be found so.
    pub meets: Vec<Vec<Crease>>,
}

/// A branch of where two surfaces meet, as stretches each fitted on its own: each starts where
/// the one before it ends and runs on along the same tangent, and they are split where the
/// surfaces' own laws change, as where a chain's links meet.
pub(in crate::blend) type Crease = Vec<crate::geom::BSpline>;

/// Whether a segment that is `piece` outright is built so in a solid: a cylinder is, its contacts
/// lines and the faces behind them planes, and a torus, its contacts circles about its axis and
/// the faces behind them turned about it too, each a cone, a cylinder or a plane. A pipe about an
/// ellipse, whose own surface is fitted along it, is fitted with the rest.
pub(super) fn exact(piece: &Piece) -> bool {
    matches!(piece, Piece::Tube(_) | Piece::Ring(_))
}

/// One coedge of a loop being built: the edge, whether against its parameter, and its parameter
/// curve where it is a line of the face's own parameters.
type Use = (EdgeId, bool, Option<PCurve>);

/// The piece made from `segments`, the fitted blend along the chain from the first's start to the
/// last's end ([`Spec`]).
pub(super) fn solid(
    ctx: &Ctx,
    roll: &Roll,
    segments: &[Segment],
    names: &[BTreeSet<FaceName>],
    spec: &Spec,
) -> Result<Brep> {
    let Some(kk) = spec.keep else {
        return lifted(ctx, roll, segments, names, spec);
    };
    let kl = 1 - kk;
    let keep_face = roll.links[0].faces[kk];
    if roll.links.iter().any(|l| l.faces[kk] != keep_face) {
        return unsupported("made as a solid whose side changes face");
    }
    let Surface::Plane(keep_plane) = &roll.body.face(keep_face).surface else {
        return unsupported("made as a solid on no plane face");
    };
    let keep_plane = keep_plane.clone();
    if segments.is_empty() {
        return unsupported("made as a solid of no segment");
    }
    let lift = spec.lift;
    // The points behind a section's contacts: off the lifted side's face, away from the ball,
    // and along the kept side's plane past the chain's point.
    struct Behind {
        keep: Point3,
        lifted: Point3,
        q1: Point3,
        q2: Point3,
        centre: Point3,
        guess: super::Guess,
    }
    // Both lie in the plane of the section's arc, which a contact off the plane square to the
    // chain takes out of that plane: `q2` where the arc's plane meets the kept plane, past the
    // chain's line there.
    let n_keep = keep_plane.frame.z;
    let behind_of = |sec: &Section, t: f64| -> Result<Behind> {
        let (p, d, _) = roll.frame(roll.place(t))?;
        let (ck, cl) = (sec.contact[kk], sec.contact[kl]);
        let arc_normal = (sec.contact[0] - sec.centre).cross(sec.contact[1] - sec.centre);
        let (Some(off), Some(on)) = (
            roll.behind_way(kl, sec, lift),
            arc_normal.cross(n_keep).unit(),
        ) else {
            return unsupported("made as a solid whose section closes up");
        };
        let on = if on.dot(p - ck) < 0.0 { -on } else { on };
        // Where the line from `ck` along `on` crosses the chain's line through `p` along `d`.
        let across = on.cross(d);
        if across.norm() <= 0.1 {
            return unsupported("made as a solid whose section runs along its chain");
        }
        let reach = (p - ck).cross(d).dot(across) / across.dot(across);
        Ok(Behind {
            keep: ck,
            lifted: cl,
            q1: cl + off * lift,
            q2: ck + on * (reach + lift),
            centre: sec.centre,
            guess: sec.guess(),
        })
    };
    let behind = |t: f64, guess: Option<super::Guess>| -> Result<Behind> {
        behind_of(&roll.section(t, guess)?, t)
    };

    // Each segment's two curves behind its contacts, interpolated at its own parameters, so they
    // share its knots and each closing face is the ruled surface between two of them.
    // A segment that is a closed-form piece has lines there, drawn between its ends.
    let mut q1s: Vec<Option<BSpline>> = Vec::with_capacity(segments.len());
    let mut q2s: Vec<Option<BSpline>> = Vec::with_capacity(segments.len());
    for sg in segments {
        ctx.poll()?;
        if sg.exact().is_some() {
            q1s.push(None);
            q2s.push(None);
            continue;
        }
        let steps = sg.even_steps();
        if steps.iter().any(|p| p.len() < 4) {
            return unsupported("made as a solid of too few sections");
        }
        // Piece by piece, each piece's first point the one before's last, found once.
        let mut guess = None;
        let (mut a1, mut a2): (Vec<Vec<Point3>>, Vec<Vec<Point3>>) = (Vec::new(), Vec::new());
        for params in &steps {
            let (mut r1, mut r2) = (
                Vec::with_capacity(params.len()),
                Vec::with_capacity(params.len()),
            );
            for (i, &t) in params.iter().enumerate() {
                if i == 0
                    && let (Some(p1), Some(p2)) = (a1.last(), a2.last())
                {
                    r1.push(*p1.last().expect("a point"));
                    r2.push(*p2.last().expect("a point"));
                    continue;
                }
                let b = behind(t, guess)?;
                guess = Some(b.guess);
                r1.push(b.q1);
                r2.push(b.q2);
            }
            a1.push(r1);
            a2.push(r2);
        }
        let (q1, q2) = (
            super::interpolated_pieces(&a1, &steps)?,
            super::interpolated_pieces(&a2, &steps)?,
        );
        let same = |c: &BSpline| {
            let (x, y) = (c.knots(), sg.contact()[kl].knots());
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(p, q)| (p - q).abs() <= 1e-12 * (1.0 + p.abs()))
        };
        if !same(&q1) || !same(&q2) {
            return unsupported("made as a solid of a segment not fitted on even steps");
        }
        q1s.push(Some(q1));
        q2s.push(Some(q2));
    }

    let mut out = Brep::new();
    let mut pool: Vec<VertexId> = Vec::new();
    let mut vertex_at = |out: &mut Brep, p: Point3| -> VertexId {
        if let Some(&w) = pool
            .iter()
            .find(|&&w| out.vertex(w).point.dist(p) <= tol::LINEAR)
        {
            return w;
        }
        let w = out.add_vertex(p);
        pool.push(w);
        w
    };
    let line = |out: &mut Brep, a: (VertexId, Point3), b: (VertexId, Point3)| -> Result<EdgeId> {
        let Some((l, len)) = Line::through(a.1, b.1) else {
            return unsupported("made as a solid whose section closes up");
        };
        Ok(out.add_edge(Curve::Line(l), (0.0, len), a.0, b.0))
    };

    // At each bound: the section's arc, the lines behind its contacts, and its four points.
    let mut bounds: Vec<f64> = segments.iter().map(|sg| sg.a).collect();
    bounds.push(segments.last().expect("checked above").b);
    let last = bounds.len() - 1;
    struct Bound {
        arc: EdgeId,
        // Contact `kl` to `q1`, `q1` to `q2`, and on the kept plane contact `kk` to `q2`.
        lifted: EdgeId,
        across: EdgeId,
        kept: Option<EdgeId>,
        v: [VertexId; 4],
        centre: Point3,
    }
    let mut at: Vec<Bound> = Vec::with_capacity(bounds.len());
    for (bi, &s) in bounds.iter().enumerate() {
        // Where a segment either side is a closed-form piece, the section is the piece's own, so
        // the piece's lines end on it exactly.
        let owner = [bi.checked_sub(1), (bi < segments.len()).then_some(bi)]
            .into_iter()
            .flatten()
            .find_map(|j| segments[j].exact())
            .map(|ex| ex.piece.section(ex.end(s), roll.radius));
        let sec = match owner {
            Some(sec) => sec,
            None => roll.section(s, None)?,
        };
        let b = behind_of(&sec, s)?;
        let vk = vertex_at(&mut out, b.keep);
        let vl = vertex_at(&mut out, b.lifted);
        let v1 = vertex_at(&mut out, b.q1);
        let v2 = vertex_at(&mut out, b.q2);
        let ends = if kk == 0 { [vk, vl] } else { [vl, vk] };
        let arc = out.add_edge(
            Curve::Nurbs(Box::new(sec.curve()?)),
            (0.0, 1.0),
            ends[0],
            ends[1],
        );
        let lifted = line(&mut out, (vl, b.lifted), (v1, b.q1))?;
        let across = line(&mut out, (v1, b.q1), (v2, b.q2))?;
        let kept = if bi == 0 || bi == last {
            Some(line(&mut out, (vk, b.keep), (v2, b.q2))?)
        } else {
            None
        };
        at.push(Bound {
            arc,
            lifted,
            across,
            kept,
            v: [vk, vl, v1, v2],
            centre: sec.centre,
        });
    }
    // Each segment's contact pieces and the two curves behind them.
    let mut contacts: Vec<[Vec<EdgeId>; 2]> = Vec::with_capacity(segments.len());
    let mut pieces: Vec<[EdgeId; 2]> = Vec::with_capacity(segments.len());
    for (j, sg) in segments.iter().enumerate() {
        let (lo, hi) = (&at[j].v, &at[j + 1].v);
        let contact = |out: &mut Brep, c: &BSpline, from: VertexId, to: VertexId| {
            vec![out.add_edge(Curve::BSpline(c.clone()), (sg.a, sg.b), from, to)]
        };
        let (Some(q1), Some(q2), None) = (&q1s[j], &q2s[j], sg.exact()) else {
            // A closed-form piece: its contacts its own lines, in their own parameter, its place
            // along the piece; the curves behind them the lines between the ends' points.
            let ex = sg.exact().expect("a piece has no fitted curves");
            let span = places(ex, sg)?;
            let own = |out: &mut Brep, k: usize, v: usize| {
                vec![own_contact(
                    out,
                    &ex.piece,
                    roll.radius,
                    span,
                    k,
                    (lo[v], hi[v]),
                )]
            };
            let ck = own(&mut out, kk, 0);
            let cl = own(&mut out, kl, 1);
            let e1 = carried(&mut out, &ex.piece, span, (lo[2], hi[2]))?;
            let e2 = carried(&mut out, &ex.piece, span, (lo[3], hi[3]))?;
            contacts.push([ck, cl]);
            pieces.push([e1, e2]);
            continue;
        };
        let ck = contact(&mut out, &sg.contact()[kk], lo[0], hi[0]);
        let cl = contact(&mut out, &sg.contact()[kl], lo[1], hi[1]);
        let e1 = out.add_edge(Curve::BSpline(q1.clone()), (sg.a, sg.b), lo[2], hi[2]);
        let e2 = out.add_edge(Curve::BSpline(q2.clone()), (sg.a, sg.b), lo[3], hi[3]);
        contacts.push([ck, cl]);
        pieces.push([e1, e2]);
    }
    // A contact's pieces run forward along it, or back.
    let forward = |es: &[EdgeId], pc: Option<PCurve>| -> Vec<Use> {
        es.iter().map(|&e| (e, false, pc.clone())).collect()
    };
    let back = |es: &[EdgeId], pc: Option<PCurve>| -> Vec<Use> {
        es.iter().rev().map(|&e| (e, true, pc.clone())).collect()
    };

    let row = |v: f64| {
        Some(PCurve::Affine {
            origin: Vec2::new(0.0, v),
            dir: Vec2::new(1.0, 0.0),
        })
    };
    let column = |u: f64, out: &Brep, e: EdgeId| {
        let len = out.edge(e).range.1;
        Some(PCurve::Affine {
            origin: Vec2::new(u, 0.0),
            dir: Vec2::new(0.0, 1.0 / len),
        })
    };
    let mut faces = Vec::new();
    for (j, sg) in segments.iter().enumerate() {
        ctx.poll()?;
        let (a, b) = (sg.a, sg.b);
        let mid = 0.5 * (a + b);
        let inside = behind(mid, None)?;
        let ([e1, e2], lo, hi) = (pieces[j], &at[j], &at[j + 1]);
        let (ck, cl) = (&contacts[j][0], &contacts[j][1]);
        let (c0, c1) = if kk == 0 { (ck, cl) } else { (cl, ck) };
        let arc_col = |u: f64| {
            Some(PCurve::Affine {
                origin: Vec2::new(u, 0.0),
                dir: Vec2::new(0.0, 1.0),
            })
        };
        let (Some(q1), Some(q2), None) = (&q1s[j], &q2s[j], sg.exact()) else {
            let ex = sg.exact().expect("a piece has no fitted curves");
            let piece = &ex.piece;
            let span = places(ex, sg)?;
            let (i0, i1) = if kk == 0 { (0, 1) } else { (1, 0) };
            faces.push(piece_face(
                &mut out,
                piece,
                roll.radius,
                span,
                [c0[0], c1[0]],
                [lo.arc, hi.arc],
                [lo.v[i0], hi.v[i0], hi.v[i1], lo.v[i1]],
                roll.names_over(sg, names),
            ));
            let half = piece.middle(0.5 * (span.0 + span.1), roll.radius);
            let x = piece.surface(roll.radius).eval(half.x, half.y);
            let middle = (inside.keep + inside.lifted + inside.q1 + inside.q2 + x) / 5.0;
            // Behind the lifted contact, and across to the kept side.
            for (bottom, top, side_lo, side_hi, ks) in [
                (cl[0], e1, lo.lifted, hi.lifted, [1, 2]),
                (e1, e2, lo.across, hi.across, [2, 3]),
            ] {
                let uses = vec![
                    (bottom, false, None),
                    (side_hi, false, None),
                    (top, true, None),
                    (side_lo, true, None),
                ];
                let corners = [lo.v[ks[0]], hi.v[ks[0]], hi.v[ks[1]], lo.v[ks[1]]];
                faces.push(behind_piece(&mut out, piece, span, corners, middle, uses)?);
            }
            continue;
        };
        // The blend face, facing the ball.
        let surface = Surface::Nurbs(Box::new(sg.surface().clone()));
        let x = surface.eval(mid, 0.5);
        let mut blend = forward(c0, row(0.0));
        blend.push((hi.arc, false, arc_col(b)));
        blend.extend(back(c1, row(1.0)));
        blend.push((lo.arc, true, arc_col(a)));
        faces.push(spline_face(
            &mut out,
            surface,
            (mid, inside.centre - x),
            blend,
            roll.names_over(sg, names),
        )?);
        // Behind the lifted contact, and across to the kept side, each facing away from the
        // section's middle.
        let middle = (inside.keep + inside.lifted + inside.q1 + inside.q2 + x) / 5.0;
        let ruled = |p: &BSpline, q: &BSpline| -> Result<NurbsSurface> {
            let count = p.control_points().len();
            let mut ctrl = Vec::with_capacity(2 * count);
            for i in 0..count {
                ctrl.extend([p.control_points()[i], q.control_points()[i]]);
            }
            NurbsSurface::new(
                (3, 1),
                (p.knots().to_vec(), vec![0.0, 0.0, 1.0, 1.0]),
                (count, 2),
                ctrl,
                None,
            )
        };
        for (s0, s1, bottom, top, side_lo, side_hi) in [
            (&sg.contact()[kl], q1, cl.clone(), e1, lo.lifted, hi.lifted),
            (q1, q2, vec![e1], e2, lo.across, hi.across),
        ] {
            let surface = Surface::Nurbs(Box::new(ruled(s0, s1)?));
            let x = surface.eval(mid, 0.5);
            let mut loop_ = forward(&bottom, row(0.0));
            loop_.extend([
                (side_hi, false, column(b, &out, side_hi)),
                (top, true, row(1.0)),
                (side_lo, true, column(a, &out, side_lo)),
            ]);
            faces.push(spline_face(
                &mut out,
                surface,
                (mid, x - middle),
                loop_,
                [FaceName::new(MARK, "behind")],
            )?);
        }
    }
    // The kept side, on its plane, facing away from the ball.
    let kept_first = at[0].kept.expect("an end's line");
    let kept_last = at[last].kept.expect("an end's line");
    let mut keep: Vec<Use> = contacts.iter().flat_map(|c| forward(&c[0], None)).collect();
    keep.push((kept_last, false, None));
    keep.extend(pieces.iter().rev().map(|p| (p[1], true, None)));
    keep.push((kept_first, true, None));
    let mid = 0.5 * (segments[0].a + segments[0].b);
    let inside = behind(mid, None)?;
    faces.push(plane_face(
        &mut out,
        keep_plane,
        inside.keep - inside.centre,
        keep,
        [FaceName::new(MARK, "keep")],
    )?);
    // The two ends, each in its section's plane, facing on along the chain.
    for (bi, outward) in [(0, -1.0), (last, 1.0)] {
        let s = bounds[bi];
        let b = &at[bi];
        let step = 1e-3 * roll.radius;
        let ahead = roll.section(s + step, Some(b.centre.into()))?.centre;
        let behind_ = roll.section(s - step, Some(b.centre.into()))?.centre;
        let along = (ahead - behind_) * outward;
        let pts = [b.v[0], b.v[1], b.v[2], b.v[3]].map(|v| out.vertex(v).point);
        let normal = (pts[1] - pts[0]).cross(pts[3] - pts[0]);
        let normal = if normal.dot(along) < 0.0 {
            -normal
        } else {
            normal
        };
        let Some(normal) = normal.unit() else {
            return unsupported("made as a solid whose end section closes up");
        };
        let plane = Plane {
            frame: Frame::new(pts[0], normal, pts[1] - pts[0])?,
        };
        let loop_ = if kl == 1 {
            vec![
                (b.arc, false, None),
                (b.lifted, false, None),
                (b.across, false, None),
                (b.kept.expect("an end's line"), true, None),
            ]
        } else {
            vec![
                (b.arc, false, None),
                (b.kept.expect("an end's line"), false, None),
                (b.across, true, None),
                (b.lifted, true, None),
            ]
        };
        faces.push(plane_face(
            &mut out,
            plane,
            normal,
            loop_,
            [FaceName::new(MARK, "behind")],
        )?);
    }
    let shell = out.add_shell(faces);
    out.add_solid(vec![shell]);
    let problems = check::check(&out);
    if !problems.is_empty() {
        return unsupported(&format!(
            "made as a solid that does not check: {}",
            problems[0]
        ));
    }
    Ok(out)
}

/// The piece made from `segments` where neither side's face is a plane all along: each section
/// closed behind both its contacts, each carried a little way off its face away from the ball,
/// and from each of those straight to a point the same way behind the chain's, so the section
/// takes in the corner between its faces. The faces behind the contacts are ruled surfaces on
/// the segments' own knots, as [`solid`]'s are, and the two ends lie in the end sections' planes.
fn lifted(
    ctx: &Ctx,
    roll: &Roll,
    segments: &[Segment],
    names: &[BTreeSet<FaceName>],
    spec: &Spec,
) -> Result<Brep> {
    if segments.is_empty() {
        return unsupported("made as a solid of no segment");
    }
    let lift = spec.lift;
    // A section's contacts and centre, and the points behind it: off contact 0, behind the
    // chain's point, and off contact 1, each away from the ball.
    struct Behind {
        contact: [Point3; 2],
        q: [Point3; 3],
        centre: Point3,
        guess: super::Guess,
    }
    let behind_of = |sec: &Section, t: f64| -> Result<Behind> {
        // The chain's point, taken into the plane of the section's arc, which a section square
        // to the centres' path need not hold it in.
        let (p, _, _) = roll.frame(roll.place(t))?;
        let Some(normal) = (sec.contact[0] - sec.centre)
            .cross(sec.contact[1] - sec.centre)
            .unit()
        else {
            return unsupported("made as a solid whose section closes up");
        };
        let p = p - normal * (p - sec.centre).dot(normal);
        let away = |from: Point3| (from - sec.centre).unit();
        let (Some(a0), Some(a1), Some(ap)) = (
            roll.behind_way(0, sec, lift),
            roll.behind_way(1, sec, lift),
            away(p),
        ) else {
            return unsupported("made as a solid whose section closes up");
        };
        Ok(Behind {
            contact: sec.contact,
            q: [
                sec.contact[0] + a0 * lift,
                p + ap * lift,
                sec.contact[1] + a1 * lift,
            ],
            centre: sec.centre,
            guess: sec.guess(),
        })
    };
    let behind = |t: f64, guess: Option<super::Guess>| -> Result<Behind> {
        behind_of(&roll.section(t, guess)?, t)
    };
    // Each segment's three curves behind its contacts, interpolated at its own parameters. A
    // segment that is a closed-form piece has its own there, drawn between its ends.
    let mut qs: Vec<Option<[BSpline; 3]>> = Vec::with_capacity(segments.len());
    for sg in segments {
        ctx.poll()?;
        if sg.exact().is_some() {
            qs.push(None);
            continue;
        }
        let steps = sg.even_steps();
        if steps.iter().any(|p| p.len() < 4) {
            return unsupported("made as a solid of too few sections");
        }
        // Piece by piece, each piece's first point the one before's last, found once.
        let mut guess = None;
        let mut rows: [Vec<Vec<Point3>>; 3] = std::array::from_fn(|_| Vec::new());
        for params in &steps {
            let mut piece: [Vec<Point3>; 3] =
                std::array::from_fn(|_| Vec::with_capacity(params.len()));
            for (i, &t) in params.iter().enumerate() {
                if i == 0 && !rows[0].is_empty() {
                    for (row, done) in piece.iter_mut().zip(&rows) {
                        row.push(*done.last().and_then(|r| r.last()).expect("a point"));
                    }
                    continue;
                }
                let b = behind(t, guess)?;
                guess = Some(b.guess);
                for (row, q) in piece.iter_mut().zip(b.q) {
                    row.push(q);
                }
            }
            for (row, p) in rows.iter_mut().zip(piece) {
                row.push(p);
            }
        }
        let q = [
            super::interpolated_pieces(&rows[0], &steps)?,
            super::interpolated_pieces(&rows[1], &steps)?,
            super::interpolated_pieces(&rows[2], &steps)?,
        ];
        let same = |c: &BSpline| {
            let (x, y) = (c.knots(), sg.contact()[0].knots());
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(p, q)| (p - q).abs() <= 1e-12 * (1.0 + p.abs()))
        };
        if !q.iter().all(same) || !same(&sg.contact()[1]) {
            return unsupported("made as a solid of a segment not fitted on even steps");
        }
        qs.push(Some(q));
    }

    let mut out = Brep::new();
    let mut pool: Vec<VertexId> = Vec::new();
    let mut vertex_at = |out: &mut Brep, p: Point3| -> VertexId {
        if let Some(&w) = pool
            .iter()
            .find(|&&w| out.vertex(w).point.dist(p) <= tol::LINEAR)
        {
            return w;
        }
        let w = out.add_vertex(p);
        pool.push(w);
        w
    };
    let line = |out: &mut Brep, a: (VertexId, Point3), b: (VertexId, Point3)| -> Result<EdgeId> {
        let Some((l, len)) = Line::through(a.1, b.1) else {
            return unsupported("made as a solid whose section closes up");
        };
        Ok(out.add_edge(Curve::Line(l), (0.0, len), a.0, b.0))
    };

    // At each bound: the section's arc, and the lines round behind it from contact 0 to contact
    // 1, through the three points behind ([`Behind`]); and its five points, the contacts first.
    let mut bounds: Vec<f64> = segments.iter().map(|sg| sg.a).collect();
    bounds.push(segments.last().expect("checked above").b);
    let last = bounds.len() - 1;
    struct Bound {
        arc: EdgeId,
        // Contact 0 to q0, q0 to q1, q1 to q2, and contact 1 to q2.
        lines: [EdgeId; 4],
        v: [VertexId; 5],
        centre: Point3,
    }
    // Where the ball only turns, as where it stops in a round of its own radius, its contact on
    // one side stays at a point over a segment: there the segment's face is a piece of the ball
    // whose arcs meet at the point, the face behind that contact closes up, and the line from the
    // contact to the point behind it is one line at both the segment's ends.
    let poles: Vec<[bool; 2]> = segments
        .iter()
        .map(|sg| {
            // Along a closed-form piece both contacts move.
            if sg.exact().is_some() {
                return [false; 2];
            }
            [0, 1].map(|k| {
                let c = &sg.contact()[k];
                let start = c.eval(sg.a);
                (1..=super::KNOT_STEPS).all(|i| {
                    c.eval(sg.a + (sg.b - sg.a) * i as f64 / super::KNOT_STEPS as f64)
                        .dist(start)
                        <= tol::LINEAR
                })
            })
        })
        .collect();
    if poles.iter().any(|p| p[0] && p[1]) {
        return unsupported("made as a solid whose ball stands still");
    }
    let mut at: Vec<Bound> = Vec::with_capacity(bounds.len());
    for (bi, &s) in bounds.iter().enumerate() {
        // Where a segment either side is a closed-form piece, the section is the piece's own.
        let owner = [bi.checked_sub(1), (bi < segments.len()).then_some(bi)]
            .into_iter()
            .flatten()
            .find_map(|j| segments[j].exact())
            .map(|ex| ex.piece.section(ex.end(s), roll.radius));
        let sec = match owner {
            Some(sec) => sec,
            None => roll.section(s, None)?,
        };
        let b = behind_of(&sec, s)?;
        let (c, q) = (b.contact, b.q);
        let v = [c[0], c[1], q[0], q[1], q[2]].map(|p| vertex_at(&mut out, p));
        let arc = out.add_edge(Curve::Nurbs(Box::new(sec.curve()?)), (0.0, 1.0), v[0], v[1]);
        // A line the segment before keeps from its bound where its contact there stays put.
        let kept = |w: usize| -> Option<EdgeId> {
            let j = bi.checked_sub(1)?;
            let k = match w {
                0 => 0,
                3 => 1,
                _ => return None,
            };
            poles[j][k].then_some(at[j].lines[w])
        };
        let ends = [
            (v[0], c[0], v[2], q[0]),
            (v[2], q[0], v[3], q[1]),
            (v[3], q[1], v[4], q[2]),
            (v[1], c[1], v[4], q[2]),
        ];
        let mut made = Vec::with_capacity(4);
        for (w, &(va, pa, vb, pb)) in ends.iter().enumerate() {
            made.push(match kept(w) {
                Some(e) if (out.edge(e).start, out.edge(e).end) == (va, vb) => e,
                Some(_) => {
                    return unsupported("made as a solid whose ball moves where it only turns");
                }
                None => line(&mut out, (va, pa), (vb, pb))?,
            });
        }
        let lines = [made[0], made[1], made[2], made[3]];
        at.push(Bound {
            arc,
            lines,
            v,
            centre: b.centre,
        });
    }
    let row = |v: f64| {
        Some(PCurve::Affine {
            origin: Vec2::new(0.0, v),
            dir: Vec2::new(1.0, 0.0),
        })
    };
    let column = |u: f64, out: &Brep, e: EdgeId| {
        let len = out.edge(e).range.1;
        Some(PCurve::Affine {
            origin: Vec2::new(u, 0.0),
            dir: Vec2::new(0.0, 1.0 / len),
        })
    };
    let ruled = |p: &BSpline, q: &BSpline| -> Result<NurbsSurface> {
        let count = p.control_points().len();
        let mut ctrl = Vec::with_capacity(2 * count);
        for i in 0..count {
            ctrl.extend([p.control_points()[i], q.control_points()[i]]);
        }
        NurbsSurface::new(
            (3, 1),
            (p.knots().to_vec(), vec![0.0, 0.0, 1.0, 1.0]),
            (count, 2),
            ctrl,
            None,
        )
    };
    let mut faces = Vec::new();
    for (j, sg) in segments.iter().enumerate() {
        ctx.poll()?;
        let (a, b) = (sg.a, sg.b);
        let mid = 0.5 * (a + b);
        let (lo, hi) = (&at[j], &at[j + 1]);
        if let Some(ex) = sg.exact() {
            // A closed-form piece: its face, its contacts and the curves and faces behind them
            // its own ([`piece_face`], [`behind_piece`]).
            let piece = &ex.piece;
            let span = places(ex, sg)?;
            let c = [0, 1]
                .map(|k| own_contact(&mut out, piece, roll.radius, span, k, (lo.v[k], hi.v[k])));
            let mut e = Vec::with_capacity(3);
            for i in 2..5 {
                e.push(carried(&mut out, piece, span, (lo.v[i], hi.v[i]))?);
            }
            let inside = behind(mid, None)?;
            faces.push(piece_face(
                &mut out,
                piece,
                roll.radius,
                span,
                c,
                [lo.arc, hi.arc],
                [lo.v[0], hi.v[0], hi.v[1], lo.v[1]],
                roll.names_over(sg, names),
            ));
            let half = piece.middle(0.5 * (span.0 + span.1), roll.radius);
            let x = piece.surface(roll.radius).eval(half.x, half.y);
            let middle = (inside.contact[0]
                + inside.contact[1]
                + inside.q[0]
                + inside.q[1]
                + inside.q[2]
                + x)
                / 6.0;
            // Round behind the section, as its lines run: each face's two curves and the
            // vertices they start at.
            let round = [
                (c[0], e[0], 0, 2),
                (e[0], e[1], 2, 3),
                (e[1], e[2], 3, 4),
                (c[1], e[2], 1, 4),
            ];
            for (w, (bottom, top, kb, kt)) in round.into_iter().enumerate() {
                let uses = vec![
                    (bottom, false, None),
                    (hi.lines[w], false, None),
                    (top, true, None),
                    (lo.lines[w], true, None),
                ];
                let corners = [lo.v[kb], hi.v[kb], hi.v[kt], lo.v[kt]];
                faces.push(behind_piece(&mut out, piece, span, corners, middle, uses)?);
            }
            continue;
        }
        let q = qs[j].as_ref().expect("a fitted segment has its curves");
        let along = |out: &mut Brep, c: &BSpline, k: usize| {
            out.add_edge(Curve::BSpline(c.clone()), (a, b), lo.v[k], hi.v[k])
        };
        // Where contact `k` stays put, it and the curve behind it are each the one point: no
        // contact edge, and a pole for the face behind.
        let pole = poles[j];
        let moved = |k: usize| lo.v[k] != hi.v[k] || lo.v[2 + 2 * k] != hi.v[2 + 2 * k];
        if (0..2).any(|k| pole[k] && moved(k)) {
            return unsupported("made as a solid whose ball moves where it only turns");
        }
        let c = [0, 1].map(|k| (!pole[k]).then(|| along(&mut out, &sg.contact()[k], k)));
        let mut e = Vec::with_capacity(3);
        for (i, held) in [pole[0], false, pole[1]].into_iter().enumerate() {
            e.push(if held {
                out.add_degenerate_edge(lo.v[2 + i], (a, b))
            } else {
                along(&mut out, &q[i], 2 + i)
            });
        }
        let inside = behind(mid, None)?;
        let named = roll.names_over(sg, names);
        // The blend face, facing the ball.
        let surface = Surface::Nurbs(Box::new(sg.surface().clone()));
        let x = surface.eval(mid, 0.5);
        if let Some(k) = (0..2).find(|&k| pole[k]) {
            // A piece of the ball: the sphere, its poles square to the plane of the still contact,
            // the centre and the other contact's middle, its seam half a turn from the face.
            let other = c[1 - k].expect("one side moves");
            let at_k = inside.contact[k] - inside.centre;
            let round = inside.contact[1 - k] - inside.centre;
            let (Some(z), Some(xd)) = (at_k.cross(round).unit(), (-(at_k + round)).unit()) else {
                return unsupported("made as a solid whose ball turns through a half turn");
            };
            let sphere = Sphere {
                frame: Frame::new(inside.centre, z, xd)?,
                radius: roll.radius,
            };
            let uses = if k == 0 {
                vec![
                    (hi.arc, false, None),
                    (other, true, None),
                    (lo.arc, true, None),
                ]
            } else {
                vec![
                    (other, false, None),
                    (hi.arc, false, None),
                    (lo.arc, true, None),
                ]
            };
            faces.push(ball_face(&mut out, sphere, uses, named.iter().cloned())?);
        } else {
            let arc_col = |u: f64| {
                Some(PCurve::Affine {
                    origin: Vec2::new(u, 0.0),
                    dir: Vec2::new(0.0, 1.0),
                })
            };
            let blend = vec![
                (c[0].expect("moves"), false, row(0.0)),
                (hi.arc, false, arc_col(b)),
                (c[1].expect("moves"), true, row(1.0)),
                (lo.arc, true, arc_col(a)),
            ];
            faces.push(spline_face(
                &mut out,
                surface,
                (mid, inside.centre - x),
                blend,
                named.iter().cloned(),
            )?);
        }
        // Round behind the section, each face facing away from its middle.
        let middle =
            (inside.contact[0] + inside.contact[1] + inside.q[0] + inside.q[1] + inside.q[2] + x)
                / 6.0;
        let curves = [
            (&sg.contact()[0], c[0]),
            (&q[0], Some(e[0])),
            (&q[1], Some(e[1])),
            (&q[2], Some(e[2])),
            (&sg.contact()[1], c[1]),
        ];
        for w in 0..4 {
            // The face from a still contact to the point behind it closes up.
            if (w == 0 && pole[0]) || (w == 3 && pole[1]) {
                continue;
            }
            // The last runs from contact 1 to the curve behind it, as its lines do.
            let (bottom, top) = if w == 3 {
                (curves[4], curves[3])
            } else {
                (curves[w], curves[w + 1])
            };
            let surface = Surface::Nurbs(Box::new(ruled(bottom.0, top.0)?));
            let x = surface.eval(mid, 0.5);
            let (Some(low), Some(high)) = (bottom.1, top.1) else {
                return unsupported("made as a solid whose ball moves where it only turns");
            };
            let loop_ = vec![
                (low, false, row(0.0)),
                (hi.lines[w], false, column(b, &out, hi.lines[w])),
                (high, true, row(1.0)),
                (lo.lines[w], true, column(a, &out, lo.lines[w])),
            ];
            faces.push(spline_face(
                &mut out,
                surface,
                (mid, x - middle),
                loop_,
                [FaceName::new(MARK, "behind")],
            )?);
        }
    }
    // The two ends, each in its section's plane, facing on along the chain.
    for (bi, outward) in [(0, -1.0), (last, 1.0)] {
        let s = bounds[bi];
        let b = &at[bi];
        let step = 1e-3 * roll.radius;
        let ahead = roll.section(s + step, Some(b.centre.into()))?.centre;
        let behind_ = roll.section(s - step, Some(b.centre.into()))?.centre;
        let along = (ahead - behind_) * outward;
        let pts = b.v.map(|v| out.vertex(v).point);
        let normal = (pts[1] - pts[0]).cross(pts[3] - pts[0]);
        let normal = if normal.dot(along) < 0.0 {
            -normal
        } else {
            normal
        };
        let Some(normal) = normal.unit() else {
            return unsupported("made as a solid whose end section closes up");
        };
        let plane = Plane {
            frame: Frame::new(pts[0], normal, pts[1] - pts[0])?,
        };
        let loop_ = vec![
            (b.arc, false, None),
            (b.lines[3], false, None),
            (b.lines[2], true, None),
            (b.lines[1], true, None),
            (b.lines[0], true, None),
        ];
        faces.push(plane_face(
            &mut out,
            plane,
            normal,
            loop_,
            [FaceName::new(MARK, "behind")],
        )?);
    }
    let shell = out.add_shell(faces);
    out.add_solid(vec![shell]);
    let problems = check::check(&out);
    if !problems.is_empty() {
        return unsupported(&format!(
            "made as a solid that does not check: {}",
            problems[0]
        ));
    }
    Ok(out)
}

/// The face on spline `surface` whose loop `uses` runs anticlockwise in its parameters, facing
/// `outward` at its parameter `u` and middle across: the loop turned round where the surface's
/// own normal faces the other way.
fn spline_face(
    out: &mut Brep,
    surface: Surface,
    (u, outward): (f64, Vec3),
    uses: Vec<Use>,
    names: impl IntoIterator<Item = FaceName>,
) -> Result<crate::topo::FaceId> {
    let reversed = surface.normal(u, 0.5).dot(outward) < 0.0;
    let uses = if reversed { turned(uses) } else { uses };
    let f = out.add_face(surface, reversed, names);
    let specs = specs(out, f, uses);
    out.add_loop(f, specs);
    Ok(f)
}

/// The face on `sphere`, a piece of the ball, facing its centre, its loop `uses` turned round where
/// it runs clockwise about that; each coedge projected onto the sphere.
fn ball_face(
    out: &mut Brep,
    sphere: Sphere,
    uses: Vec<Use>,
    names: impl IntoIterator<Item = FaceName>,
) -> Result<crate::topo::FaceId> {
    let centre = sphere.frame.origin;
    let mut pts: Vec<Point3> = Vec::new();
    for &(e, rev, _) in &uses {
        let x = out.edge(e);
        let c = x.curve.as_ref().expect("a new edge has a curve");
        for k in 0..8 {
            let f = k as f64 / 8.0;
            let f = if rev { 1.0 - f } else { f };
            pts.push(c.eval(x.range.0 + (x.range.1 - x.range.0) * f));
        }
    }
    let o = pts[0];
    let mut area = Vec3::ZERO;
    let mut middle = Vec3::ZERO;
    for i in 0..pts.len() {
        area += (pts[i] - o).cross(pts[(i + 1) % pts.len()] - o);
        middle += pts[i];
    }
    let middle = middle * (1.0 / pts.len() as f64);
    let uses = if area.dot(centre - middle) < 0.0 {
        turned(uses)
    } else {
        uses
    };
    let f = out.add_face(Surface::Sphere(sphere), true, names);
    let specs = specs(out, f, uses);
    out.add_loop(f, specs);
    Ok(f)
}

/// The face on `plane` facing `outward`, its loop `uses` turned round where it runs clockwise
/// about that.
fn plane_face(
    out: &mut Brep,
    plane: Plane,
    outward: Vec3,
    uses: Vec<Use>,
    names: impl IntoIterator<Item = FaceName>,
) -> Result<crate::topo::FaceId> {
    let mut pts: Vec<Point3> = Vec::new();
    for &(e, rev, _) in &uses {
        let x = out.edge(e);
        let c = x.curve.as_ref().expect("a new edge has a curve");
        for k in 0..8 {
            let f = k as f64 / 8.0;
            let f = if rev { 1.0 - f } else { f };
            pts.push(c.eval(x.range.0 + (x.range.1 - x.range.0) * f));
        }
    }
    let o = pts[0];
    let mut area = Vec3::ZERO;
    for i in 0..pts.len() {
        area += (pts[i] - o).cross(pts[(i + 1) % pts.len()] - o);
    }
    let uses = if area.dot(outward) < 0.0 {
        turned(uses)
    } else {
        uses
    };
    let reversed = plane.frame.z.dot(outward) < 0.0;
    let f = out.add_face(Surface::Plane(plane), reversed, names);
    let specs = specs(out, f, uses);
    out.add_loop(f, specs);
    Ok(f)
}

/// The places on its piece of the two ends of `sg`, a segment that is the closed-form piece `ex`,
/// the start's before the end's.
fn places(ex: &Exact, sg: &Segment) -> Result<(f64, f64)> {
    let (ta, tb) = (ex.end(sg.a), ex.end(sg.b));
    if tb <= ta {
        return unsupported("made as a solid of a piece that runs against its chain");
    }
    Ok((ta, tb))
}

/// Contact `k` of a closed-form piece between the vertices `ends`, over the places `span`: its
/// own line or circle, in its own parameter.
fn own_contact(
    out: &mut Brep,
    piece: &Piece,
    radius: f64,
    span: (f64, f64),
    k: usize,
    ends: (VertexId, VertexId),
) -> EdgeId {
    let (c, shift) = piece.contact(k, radius);
    out.add_edge(c, (span.0 - shift, span.1 - shift), ends.0, ends.1)
}

/// The curve a point behind a closed-form piece's section runs on between the vertices `ends`,
/// where it stands at the places `span`: along a line the line between them, and round a ring,
/// where every section lies in its half plane through the axis and the points behind its contacts
/// with it, a circle about the axis.
fn carried(
    out: &mut Brep,
    piece: &Piece,
    span: (f64, f64),
    ends: (VertexId, VertexId),
) -> Result<EdgeId> {
    let (pa, pb) = (out.vertex(ends.0).point, out.vertex(ends.1).point);
    let Piece::Ring(r) = piece else {
        let Some((l, len)) = Line::through(pa, pb) else {
            return unsupported("made as a solid whose section closes up");
        };
        return Ok(out.add_edge(Curve::Line(l), (0.0, len), ends.0, ends.1));
    };
    let d = pa - r.frame.origin;
    let h = d.dot(r.frame.z);
    let c = r.about(Vec2::new((d - r.frame.z * h).norm(), h));
    if c.eval(span.0).dist(pa) > tol::LINEAR || c.eval(span.1).dist(pb) > tol::LINEAR {
        return unsupported("made as a solid whose ring's sections leave its axis");
    }
    Ok(out.add_edge(c, span, ends.0, ends.1))
}

/// The blend face of a closed-form piece over the places `span`, on the piece's own surface,
/// facing the ball: the surface's natural normal points away from the ball's centres, so the
/// face is turned. Its loop is contact 0 forward, the arc at the far end, contact 1 back and the
/// arc at the near end back; `corners` are the vertices that loop passes, from contact 0's start.
/// Each contact runs along its parameter line, and each arc, the section's own, is found on the
/// surface by projection from where it starts.
#[allow(clippy::too_many_arguments)]
fn piece_face(
    out: &mut Brep,
    piece: &Piece,
    radius: f64,
    span: (f64, f64),
    contacts: [EdgeId; 2],
    arcs: [EdgeId; 2],
    corners: [VertexId; 4],
    names: impl IntoIterator<Item = FaceName>,
) -> crate::topo::FaceId {
    let seeded = |out: &Brep, e: EdgeId, rev: bool, t: f64| {
        let x = out.edge(e);
        let at = if rev { x.range.1 } else { x.range.0 };
        let p = x.curve.as_ref().expect("an arc has a curve").eval(at);
        Some(PCurve::Projected {
            seed: piece.uv(p, t),
        })
    };
    let own = |k: usize| Some(piece.row(k, &|| Vec2::ZERO));
    let uses = vec![
        (contacts[0], false, own(0)),
        (arcs[1], false, seeded(out, arcs[1], false, span.1)),
        (contacts[1], true, own(1)),
        (arcs[0], true, seeded(out, arcs[0], true, span.0)),
    ];
    // The loop as given runs anticlockwise in the surface's parameters or not as the piece lays
    // them out; a turned face's runs clockwise in them.
    let places = [span.0, span.1, span.1, span.0];
    let at: Vec<Vec2> = (0..4)
        .map(|i| piece.uv(out.vertex(corners[i]).point, places[i]))
        .collect();
    let area: f64 = (0..4)
        .map(|i| {
            let (p, q) = (at[i], at[(i + 1) % 4]);
            p.x * q.y - q.x * p.y
        })
        .sum();
    let uses = if area > 0.0 { turned(uses) } else { uses };
    let face = out.add_face(piece.surface(radius), true, names);
    let specs = specs(out, face, uses);
    out.add_loop(face, specs);
    face
}

/// A face behind a closed-form piece's section, between two of the curves its points run on:
/// along a line the plane between two parallel lines, and round a ring what the line between the
/// two points sweeps about the axis ([`about_axis`]). `corners` are the first curve's two ends
/// and the second's, far end first, as the loop `uses` passes them: the first curve forward, the
/// line at the far end, the second back and the line at the near end back. It faces away from
/// `middle`, a point inside the piece halfway along.
fn behind_piece(
    out: &mut Brep,
    piece: &Piece,
    span: (f64, f64),
    corners: [VertexId; 4],
    middle: Point3,
    uses: Vec<Use>,
) -> Result<crate::topo::FaceId> {
    let pts = corners.map(|v| out.vertex(v).point);
    let names = [FaceName::new(MARK, "behind")];
    if let Piece::Ring(r) = piece {
        return about_axis(out, r, span, [pts[0], pts[3]], middle, uses, names);
    }
    let Some(normal) = (pts[1] - pts[0]).cross(pts[3] - pts[0]).unit() else {
        return unsupported("made as a solid whose section closes up");
    };
    let plane = Plane {
        frame: Frame::new(pts[0], normal, pts[1] - pts[0])?,
    };
    let centre = (pts[0] + pts[1] + pts[2] + pts[3]) / 4.0;
    plane_face(out, plane, centre - middle, uses, names)
}

/// The face behind a ring's contact: the straight line between `ends`, two points of the section at
/// the ring's place `places.0`, turned about the ring's axis to `places.1`, which sweeps a plane
/// square to the axis, a cylinder about it or a cone. It faces away from `middle`, a point inside
/// the piece halfway round. Its loop `uses` is the first point's circle forward, the line at the
/// far place, the second point's circle back and the line at the near place back.
fn about_axis(
    out: &mut Brep,
    ring: &Ring,
    places: (f64, f64),
    ends: [Point3; 2],
    middle: Point3,
    uses: Vec<Use>,
    names: impl IntoIterator<Item = FaceName>,
) -> Result<crate::topo::FaceId> {
    let f = &ring.frame;
    // Each point's distance from the axis and height along it.
    let polar = |p: Point3| {
        let d = p - f.origin;
        let h = d.dot(f.z);
        ((d - f.z * h).norm(), h)
    };
    let ((r0, h0), (r1, h1)) = (polar(ends[0]), polar(ends[1]));
    let half = 0.5 * (places.0 + places.1);
    let within = ring.point(Vec2::new(0.5 * (r0 + r1), 0.5 * (h0 + h1)), half);
    let outward = within - middle;
    if (h1 - h0).abs() <= tol::LINEAR {
        let plane = Plane {
            frame: Frame {
                origin: f.origin + f.z * h0,
                ..*f
            },
        };
        return plane_face(out, plane, outward, uses, names);
    }
    let surface = if (r1 - r0).abs() <= tol::LINEAR {
        Surface::Cylinder(Cylinder {
            frame: *f,
            radius: r0,
        })
    } else {
        // From the lower point up, so the half angle lies within a quarter turn.
        let ((rb, hb), (rt, ht)) = if h1 > h0 {
            ((r0, h0), (r1, h1))
        } else {
            ((r1, h1), (r0, h0))
        };
        Surface::Cone(Cone {
            frame: Frame {
                origin: f.origin + f.z * hb,
                ..*f
            },
            radius: rb,
            half_angle: (rt - rb).atan2(ht - hb),
        })
    };
    // The angle round the axis is the ring's place; along a generator, the surface's own.
    let along = |p: Point3| surface.project(p).y;
    let reversed = surface.normal(half, along(within)).dot(outward) < 0.0;
    let anticlockwise = along(ends[1]) > along(ends[0]);
    let starts = [places.0, places.1, places.1, places.0];
    let uses: Vec<Use> = uses
        .into_iter()
        .zip(starts)
        .map(|((e, rev, _), u)| {
            let x = out.edge(e);
            let t = if rev { x.range.1 } else { x.range.0 };
            let p = x.curve.as_ref().expect("a new edge has a curve").eval(t);
            let seed = Vec2::new(u, along(p));
            (e, rev, Some(PCurve::Projected { seed }))
        })
        .collect();
    let uses = if anticlockwise == reversed {
        turned(uses)
    } else {
        uses
    };
    let face = out.add_face(surface, reversed, names);
    let specs = specs(out, face, uses);
    out.add_loop(face, specs);
    Ok(face)
}

/// A loop run the other way round.
fn turned(uses: Vec<Use>) -> Vec<Use> {
    uses.into_iter()
        .rev()
        .map(|(e, rev, pc)| (e, !rev, pc))
        .collect()
}

/// The coedges of a loop of face `f`: a parameter line's own curve where given, else the edge
/// projected onto the surface from where the coedge starts.
fn specs(out: &Brep, f: crate::topo::FaceId, uses: Vec<Use>) -> Vec<CoedgeSpec> {
    let surface = &out.face(f).surface;
    uses.into_iter()
        .map(|(edge, reversed, pcurve)| {
            let pcurve = pcurve.unwrap_or_else(|| {
                let x = out.edge(edge);
                let t = if reversed { x.range.1 } else { x.range.0 };
                let p = x.curve.as_ref().expect("a new edge has a curve").eval(t);
                PCurve::Projected {
                    seed: surface.project(p),
                }
            });
            CoedgeSpec {
                edge,
                reversed,
                pcurve,
            }
        })
        .collect()
}

/// Points of a round's face `f` to measure it at: a spline surface's at even steps of its
/// parameters, as its tests have always taken them; a closed form's, a cylinder or a torus, along
/// its edges and, for each point of them, halfway to the point half the boundary on, brought onto
/// the surface.
#[cfg(test)]
pub(in crate::blend) fn points_on(b: &Brep, f: crate::topo::FaceId) -> Vec<Point3> {
    let surface = &b.face(f).surface;
    if let Surface::Nurbs(s) = surface {
        let ((u0, u1), (v0, v1)) = s.domain();
        return (0..=32)
            .flat_map(|i| (0..=8).map(move |j| (i, j)))
            .map(|(i, j)| {
                s.eval(
                    u0 + (u1 - u0) * i as f64 / 32.0,
                    v0 + (v1 - v0) * j as f64 / 8.0,
                )
            })
            .collect();
    }
    assert!(
        matches!(surface, Surface::Cylinder(_) | Surface::Torus(_)),
        "a rolled round is a spline surface, a cylinder or a torus: {surface:?}"
    );
    let mut rim = Vec::new();
    for &lp in &b.face(f).loops {
        for &c in &b.lp(lp).coedges {
            let x = b.edge(b.coedge(c).edge);
            if let Some(curve) = &x.curve {
                rim.extend(
                    (0..8)
                        .map(|k| curve.eval(x.range.0 + (x.range.1 - x.range.0) * k as f64 / 8.0)),
                );
            }
        }
    }
    let n = rim.len();
    let mut out = rim.clone();
    for i in 0..n {
        let uv = surface.project((rim[i] + rim[(i + n / 2) % n]) * 0.5);
        out.push(surface.eval(uv.x, uv.y));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::f64::consts::FRAC_PI_2;

    use super::{MARK, Spec};
    use crate::{
        blend::{CHAIN_ANGLE, Corner, EdgeName, Pairs, Rims, Skip, pick, rolling},
        ctx::Ctx,
        geom::Surface,
        math::{Frame, Point3, Vec2, Vec3},
        profile::{NamedSegment, Profile},
        sweep::extrude,
        topo::Brep,
    };

    #[test]
    fn a_piece_runs_on_past_an_arc_s_ends_by_its_length_not_its_angle() {
        // A plate 5 high on a half disc of radius 10, its top rim along the arc rolled as a solid
        // run on 1 past both ends. Along the arc continued that is 1/10 of a radian, so each end
        // section's contact on the arc's wall lies at the angle π/2 + 1/10 from the x axis, the ball's radius down it, at
        // (∓10 sin 0.1, ±10 cos 0.1, 4), and the piece's farthest point back past x = 0 is the
        // point carried the lift off the wall behind it, at radius 10 + 0.1. Taken as an angle,
        // the run would carry them a whole radian round.
        let (r, h, ball, run) = (10.0, 5.0, 1.0, 1.0);
        let outline = Profile::outline(vec![
            NamedSegment::arc(Vec2::ZERO, r, -FRAC_PI_2, 2.0 * FRAC_PI_2, "arc"),
            NamedSegment::line(Vec2::new(0.0, r), Vec2::new(0.0, -r), "cut"),
        ]);
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = extrude(&outline, &at, h, "p").unwrap();
        let pair = EdgeName {
            a: "p.end",
            b: "p.arc",
            exact: false,
        };
        let chain = pick(
            &body,
            Pairs(&[pair], CHAIN_ANGLE, Rims::RIDE, Corner::Either),
            &Skip::default(),
            true,
        )
        .unwrap();
        assert_eq!(chain.len(), 1);
        let keep = (0..2)
            .find(|&k| matches!(body.face(chain[0].faces[k]).surface, Surface::Plane(_)))
            .unwrap();
        let spec = Spec {
            run,
            run_at: Vec::new(),
            keep: Some(keep),
            lift: 0.1 * ball,
            join: true,
            own_past: false,
            against: Vec::new(),
            found: None,
        };
        let names = vec![BTreeSet::new()];
        let piece = rolling::solid(
            &Ctx::NONE,
            &body,
            &chain,
            ball,
            &names,
            &[],
            &spec,
            Rims::RIDE,
        )
        .unwrap();
        let back = piece
            .vertex_ids()
            .map(|v| piece.vertex(v).point.x)
            .fold(f64::INFINITY, f64::min);
        let angle = run / r;
        assert!(
            (back + (r + spec.lift) * angle.sin()).abs() < 1e-9,
            "{back}"
        );
        let ends: Vec<Point3> = [1.0, -1.0]
            .map(|s| Point3::new(-r * angle.sin(), s * r * angle.cos(), h - ball))
            .to_vec();
        for e in ends {
            let near = piece
                .vertex_ids()
                .map(|v| piece.vertex(v).point.dist(e))
                .fold(f64::INFINITY, f64::min);
            assert!(near < 1e-9, "{near}");
        }
        assert!(
            piece
                .face_ids()
                .any(|f| piece.face(f).names.iter().any(|n| n.feature == MARK))
        );
    }

    /// The piece rolled as a solid along the one edge between faces `a` and `b` of `body`, run on
    /// `run` past both its ends, its side on whichever of the two is a plane.
    fn piece_along(body: &crate::topo::Brep, a: &str, b: &str, ball: f64, run: f64) -> Brep {
        let pair = EdgeName { a, b, exact: false };
        let chain = pick(
            body,
            Pairs(&[pair], CHAIN_ANGLE, Rims::RIDE, Corner::Either),
            &Skip::default(),
            true,
        )
        .unwrap();
        assert_eq!(chain.len(), 1);
        let keep = (0..2)
            .find(|&k| matches!(body.face(chain[0].faces[k]).surface, Surface::Plane(_)))
            .unwrap();
        let spec = Spec {
            run,
            run_at: Vec::new(),
            keep: Some(keep),
            lift: 0.1 * ball,
            join: true,
            own_past: false,
            against: Vec::new(),
            found: None,
        };
        let names = vec![BTreeSet::new()];
        rolling::solid(
            &Ctx::NONE,
            body,
            &chain,
            ball,
            &names,
            &[],
            &spec,
            Rims::RIDE,
        )
        .unwrap()
    }

    /// How many of `piece`'s faces lie on each kind of surface: planes, cylinders, cones, tori,
    /// and every other kind.
    fn kinds(piece: &Brep) -> [usize; 5] {
        let mut out = [0; 5];
        for f in piece.face_ids() {
            out[match piece.face(f).surface {
                Surface::Plane(_) => 0,
                Surface::Cylinder(_) => 1,
                Surface::Cone(_) => 2,
                Surface::Torus(_) => 3,
                _ => 4,
            }] += 1;
        }
        out
    }

    #[test]
    fn a_piece_along_a_straight_edge_between_planes_is_its_cylinder() {
        // A block's top edge, 6 long, rolled as a solid run on 1 past both ends: the ball's
        // section is the same all along, so the piece is the cylinder of the ball's radius, its
        // contacts lines, and every other face a plane. Its section is the rectangle from the
        // top's contact to the lift past the wall, the ball's radius deep, less the ball's
        // quarter disk, and its volume that section's area times its length.
        let (ball, run, len): (f64, f64, f64) = (0.5, 1.0, 6.0);
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = crate::primitive::block(&at, Vec3::new(len, 4.0, 3.0), "b").unwrap();
        let piece = piece_along(&body, "b.end", "b.v_max", ball, run);
        assert_eq!(kinds(&piece), [5, 1, 0, 0, 0]);
        let lift = 0.1 * ball;
        let section = (ball + lift) * ball - std::f64::consts::FRAC_PI_4 * ball * ball;
        let volume = crate::measure::volume(&piece);
        let expected = section * (len + 2.0 * run);
        assert!(
            (volume - expected).abs() < 1e-12 * expected,
            "{volume} {expected}"
        );
    }

    #[test]
    fn a_piece_round_an_arc_between_a_plane_and_its_cylinder_is_its_torus() {
        // The half disc's top rim again: every half plane through the arc's axis meets the top
        // and the wall alike, so the piece is the torus of the ball's centres' circle, its
        // contacts circles, and behind them the plane ring from the wall's contact out by the
        // lift and the cylinder up from there to the top. The section is as a straight edge's,
        // and the volume it sweeps round the axis is, by Pappus's centroid theorem, the angle
        // times each part's area times its centroid's distance from the axis: the rectangle's
        // halfway between its sides, the quarter disk's 4/(3π) of the ball's radius out from the
        // ball's centre.
        let (r, h, ball, run): (f64, f64, f64, f64) = (10.0, 5.0, 1.0, 1.0);
        let outline = Profile::outline(vec![
            NamedSegment::arc(Vec2::ZERO, r, -FRAC_PI_2, 2.0 * FRAC_PI_2, "arc"),
            NamedSegment::line(Vec2::new(0.0, r), Vec2::new(0.0, -r), "cut"),
        ]);
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = extrude(&outline, &at, h, "p").unwrap();
        let piece = piece_along(&body, "p.end", "p.arc", ball, run);
        assert_eq!(kinds(&piece), [4, 1, 0, 1, 0]);
        let lift = 0.1 * ball;
        let angle = 2.0 * FRAC_PI_2 + 2.0 * run / r;
        let rectangle = (ball + lift) * ball * (r + 0.5 * (lift - ball));
        let quarter = std::f64::consts::FRAC_PI_4
            * ball
            * ball
            * (r - ball + 4.0 * ball / (3.0 * std::f64::consts::PI));
        let expected = angle * (rectangle - quarter);
        let volume = crate::measure::volume(&piece);
        assert!(
            (volume - expected).abs() < 1e-10 * expected,
            "{volume} {expected}"
        );
    }

    #[test]
    fn a_piece_along_a_straight_edge_between_two_cylinders_is_its_cylinder() {
        // A lens, two arcs of radius 10 about centres 12 apart, 20 high: the edge at a tip runs
        // between two cylinders, so neither side is a plane and the piece is closed off both its
        // faces. Both are the same in every plane square to the edge, so the ball's section is
        // too: the piece is the cylinder of the ball's radius, the four faces behind its section
        // planes between parallel lines, and its two ends planes.
        let (rho, half, height, ball): (f64, f64, f64, f64) = (10.0, 6.0, 20.0, 0.5);
        let open = ((rho * rho - half * half).sqrt() / half).atan();
        let outline = Profile::outline(vec![
            NamedSegment::arc(Vec2::new(-half, 0.0), rho, -open, 2.0 * open, "a"),
            NamedSegment::arc(
                Vec2::new(half, 0.0),
                rho,
                std::f64::consts::PI - open,
                2.0 * open,
                "b",
            ),
        ]);
        let at = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).unwrap();
        let body = extrude(&outline, &at, height, "lens").unwrap();
        let pair = EdgeName {
            a: "lens.a",
            b: "lens.b",
            exact: false,
        };
        let chain = pick(
            &body,
            Pairs(&[pair], CHAIN_ANGLE, Rims::RIDE, Corner::Either),
            &Skip::default(),
            true,
        )
        .unwrap();
        assert!(!chain.is_empty());
        let spec = Spec {
            run: 1.0,
            run_at: Vec::new(),
            keep: None,
            lift: 0.1 * ball,
            join: true,
            own_past: false,
            against: Vec::new(),
            found: None,
        };
        let names = vec![BTreeSet::new()];
        let piece = rolling::solid(
            &Ctx::NONE,
            &body,
            &chain[..1],
            ball,
            &names,
            &[],
            &spec,
            Rims::RIDE,
        )
        .unwrap();
        assert_eq!(kinds(&piece), [6, 1, 0, 0, 0]);
        // Its length is the edge's and the run past both ends.
        let (lo, hi) = piece
            .vertex_ids()
            .map(|v| piece.vertex(v).point.z)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), z| {
                (lo.min(z), hi.max(z))
            });
        assert!((hi - lo - (height + 2.0)).abs() < 1e-9, "{lo} {hi}");
    }

    #[test]
    fn a_piece_round_a_cone_s_rim_closes_behind_its_contact_on_a_cone() {
        // A frustum's top rim, its wall leaning in by a fifth of a radian: the wall's contact is
        // carried off the wall along the wall's normal, which is no line square to the axis or
        // along it, so the face behind it is a cone about the axis, and the piece is the torus,
        // the top's plane, the two end planes, that cone and one more face across to the top,
        // each turned about the axis.
        let (r, h, lean, ball, run): (f64, f64, f64, f64, f64) = (10.0, 5.0, 0.2, 1.0, 1.0);
        let top = r - h * lean.tan();
        let section = Profile::outline(vec![
            NamedSegment::line(Vec2::new(0.0, 0.0), Vec2::new(r, 0.0), "bottom"),
            NamedSegment::line(Vec2::new(r, 0.0), Vec2::new(top, h), "wall"),
            NamedSegment::line(Vec2::new(top, h), Vec2::new(0.0, h), "top"),
            NamedSegment::line(Vec2::new(0.0, h), Vec2::new(0.0, 0.0), "axis"),
        ]);
        let plane = Frame::new(Vec3::ZERO, Vec3::new(0.0, -1.0, 0.0), Vec3::X).unwrap();
        let body = crate::sweep::revolve(
            &section,
            &plane,
            Vec3::ZERO,
            Vec3::Z,
            std::f64::consts::PI,
            "f",
        )
        .unwrap();
        let piece = piece_along(&body, "f.top", "f.wall", ball, run);
        let found = kinds(&piece);
        assert_eq!(found[3], 1, "{found:?}");
        assert_eq!(found[4], 0, "{found:?}");
        assert!(found[2] >= 1, "{found:?}");
    }
}
