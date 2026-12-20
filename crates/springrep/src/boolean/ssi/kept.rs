//! What two faces' surfaces were traced to meet in, kept on the first face's memo with everything
//! the trace was worked out from, so a boolean that meets the same two faces again (the union,
//! intersection and differences of one pair of solids all trace the same face pairs from the same
//! seeds) takes the trace it made before.
//!
//! [`super::march::trace`] reads nothing but its surfaces, its region and its seeds: no clock, no
//! count and no state another call leaves behind that changes its answer. What a surface works
//! out of itself on first use depends on that surface alone, so it comes out alike whichever call
//! asks first. The same inputs to the last bit therefore give the same answer to the last bit,
//! and an answer is given again only where all of them are the same to the bit. The faces only
//! say where an answer is kept and looked for: a memo can pass to a face a hair away from its
//! own, so the bits of both surfaces are compared all the same.

use std::sync::{Arc, Weak};

use super::SsiCurve;
use crate::{
    Result,
    codec::{Codec, Writer},
    geom::Surface,
    math::{Aabb, Point3},
    topo::FaceMemo,
};

/// What one trace returns.
pub(super) type Traced = Result<(Vec<SsiCurve>, Vec<Point3>)>;

/// How many traces one face keeps: a boolean of two solids traces each face against a few faces
/// of the other, and the next boolean of the same two traces them again. A face carried through a
/// long run of booleans keeps no more, the oldest going first.
const MOST: usize = 16;

/// The two faces a boolean traces, by their memos, in the order the trace takes their surfaces.
/// What the trace finds is kept on `a`'s memo, for `b`'s.
#[derive(Clone, Copy)]
pub(crate) struct Faces<'a> {
    pub a: &'a FaceMemo,
    pub b: &'a Arc<FaceMemo>,
}

/// The traces kept on a face's memo (see [`FaceMemo::meetings`]), for the builder alone: the
/// checker never reads them.
#[derive(Debug, Default)]
pub(crate) struct Meetings(Vec<Meeting>);

/// One kept trace: the memo of the face it was traced against, held weakly so the entry goes
/// once that memo does, its two surfaces in order, the bits of its region and seeds, and its
/// answer.
#[derive(Debug)]
struct Meeting {
    other: Weak<FaceMemo>,
    a: Surface,
    b: Surface,
    rest: Vec<u8>,
    answer: Traced,
}

impl Meetings {
    /// Drops every entry whose other face's memo is gone: no face can meet that face again.
    fn prune(&mut self) {
        self.0.retain(|m| m.other.strong_count() > 0);
    }
}

/// Whether `a` and `b` are one surface to the last bit, for every surface the trace keeps: a
/// spline by [`crate::geom::NurbsSurface::same_bits`], which holds the sweep it was made by to the
/// same one, and a plane, cylinder, cone, sphere or torus by the bits of every field. Any other
/// surface is never kept, as one built on a curve could carry a spline whose sweep its bits omit.
fn same(a: &Surface, b: &Surface) -> bool {
    match (a, b) {
        (Surface::Nurbs(x), Surface::Nurbs(y)) => x.same_bits(y),
        _ => keeps(a) && keeps(b) && bytes(a) == bytes(b),
    }
}

/// Whether a trace on `s` is kept: a spline, or a surface whose fields are all numbers.
fn keeps(s: &Surface) -> bool {
    matches!(
        s,
        Surface::Nurbs(_)
            | Surface::Plane(_)
            | Surface::Cylinder(_)
            | Surface::Cone(_)
            | Surface::Sphere(_)
            | Surface::Torus(_)
    )
}

fn bytes<T: Codec>(x: &T) -> Vec<u8> {
    let mut w = Writer::default();
    x.put(&mut w);
    w.0
}

/// The bits of the region and the seeds, in order.
fn rest(region: &Aabb, seeds: &[Point3]) -> Vec<u8> {
    let mut w = Writer::default();
    region.put(&mut w);
    seeds.len().put(&mut w);
    for s in seeds {
        s.put(&mut w);
    }
    w.0
}

/// `trace(a, b, region, seeds)`, given again where `faces`, the faces whose surfaces `a` and `b`
/// are, were traced from the same inputs before in the same order, and kept when traced now.
///
/// An answer is kept for the faces in the order given, so a boolean with its operands swapped,
/// which traces its faces' surfaces the other way round, keeps its own. An answer is never kept
/// where the trace was canceled: that comes of the run and not of the inputs. Every other error a
/// trace returns comes of its inputs alone, as above, and is kept as an answer is.
pub(super) fn traced(
    faces: Option<Faces>,
    a: &Surface,
    b: &Surface,
    region: &Aabb,
    seeds: &[Point3],
    trace: impl FnOnce() -> Traced,
) -> Traced {
    let Some(faces) = faces.filter(|_| keeps(a) && keeps(b)) else {
        return trace();
    };
    let other = Arc::as_ptr(faces.b);
    let key = rest(region, seeds);
    let found = faces.a.meetings.lock().ok().and_then(|mut kept| {
        kept.prune();
        kept.0
            .iter()
            .find(|m| {
                // The weak hold keeps the memo's allocation, so no other memo lies at its address.
                std::ptr::eq(m.other.as_ptr(), other)
                    && m.rest == key
                    && same(&m.a, a)
                    && same(&m.b, b)
            })
            .map(|m| m.answer.clone())
    });
    if let Some(answer) = found {
        // In tests every kept answer is held to the one traced again.
        #[cfg(test)]
        HITS.with(|h| h.set(h.get() + 1));
        #[cfg(test)]
        {
            let again = trace();
            assert!(
                matches!(again, Err(crate::Error::Canceled)) || alike(&answer, &again),
                "a kept trace differs from the trace made again"
            );
        }
        return answer;
    }
    let answer = trace();
    // A trace that was canceled found nothing, and is traced again when next asked.
    if matches!(answer, Err(crate::Error::Canceled)) {
        return answer;
    }
    if let Ok(mut kept) = faces.a.meetings.lock() {
        kept.prune();
        if kept.0.len() >= MOST {
            kept.0.remove(0);
        }
        kept.0.push(Meeting {
            other: Arc::downgrade(faces.b),
            a: a.clone(),
            b: b.clone(),
            rest: key,
            answer: answer.clone(),
        });
    }
    answer
}

/// Whether two traces' answers are the same to the last bit.
#[cfg(test)]
fn alike(x: &Traced, y: &Traced) -> bool {
    let bits = |r: &(Vec<SsiCurve>, Vec<Point3>)| {
        let mut w = Writer::default();
        for c in &r.0 {
            c.curve.put(&mut w);
            c.range.put(&mut w);
            c.closed.put(&mut w);
            c.tangent.put(&mut w);
        }
        r.1.put(&mut w);
        w.0
    };
    match (x, y) {
        (Ok(x), Ok(y)) => x.0.len() == y.0.len() && bits(x) == bits(y),
        (Err(x), Err(y)) => x == y,
        _ => false,
    }
}

#[cfg(test)]
thread_local! {
    /// How many traces this thread has given again.
    static HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Forgets every trace the faces of `b` keep, for a test that counts traces made or must trace
/// afresh.
#[cfg(test)]
pub(crate) fn forget(b: &crate::topo::Brep) {
    for f in b.face_ids() {
        b.memo(f).meetings.lock().unwrap().0.clear();
    }
}

/// How many traces the faces of `b` keep, each memo counted once.
#[cfg(test)]
pub(crate) fn kept(b: &crate::topo::Brep) -> usize {
    let mut seen = std::collections::BTreeSet::new();
    b.face_ids()
        .filter(|&f| seen.insert(b.memo(f).id))
        .map(|f| b.memo(f).meetings.lock().unwrap().0.len())
        .sum()
}

/// How many traces this thread has given again.
#[cfg(test)]
pub(crate) fn hits() -> usize {
    HITS.with(|h| h.get())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        boolean,
        geom::{BSpline, Curve},
        math::{Frame, Vec2, Vec3},
        measure, primitive,
        profile::Profile,
        sweep,
    };

    fn tube(seed: u64) -> (crate::topo::Brep, crate::topo::Brep) {
        // A hand-written LCG, so every run draws the same paths and boxes.
        let mut s = seed;
        let mut next = move || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut ctrl = vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 1.5 + next())];
        while ctrl.len() < 5 {
            let l = ctrl[ctrl.len() - 1];
            ctrl.push(l + Vec3::new(next() - 0.5, next() - 0.5, 1.5 + next()));
        }
        let knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        let path = Curve::BSpline(BSpline::new(3, knots, ctrl).unwrap());
        let disc = Profile::circle(Vec2::ZERO, 0.3 + 0.2 * next());
        let twist = 2.0 * next() - 1.0;
        let a = sweep::along_curve(&disc, &Frame::WORLD, &path, (0.0, 1.0), twist, "sw").unwrap();
        // Tilted a little, so its lower and upper faces cut the tube across.
        let d = Vec3::new(0.3 * (next() - 0.5), 0.3 * (next() - 0.5), 1.0)
            .unit()
            .unwrap();
        let x = Vec3::Y.cross(d).unit().unwrap();
        let frame = Frame::new(Vec3::new(-3.0, -3.0, 1.5 + next()), d, x).unwrap();
        let b = primitive::block(&frame, Vec3::new(6.0, 6.0, 6.0), "b").unwrap();
        (a, b)
    }

    /// The bits of every entity's geometry and its links, in order: what a solid is, without
    /// what its faces' memos have worked out about it so far.
    fn geometry(b: &crate::topo::Brep) -> Vec<u8> {
        let mut w = Writer::default();
        for v in b.vertex_ids() {
            b.vertex(v).point.put(&mut w);
        }
        for e in b.edge_ids() {
            let e = b.edge(e);
            e.curve.put(&mut w);
            e.range.put(&mut w);
            (e.start.index(), e.end.index()).put(&mut w);
        }
        for f in b.face_ids() {
            let f = b.face(f);
            f.surface.put(&mut w);
            f.reversed.put(&mut w);
            for &lp in &f.loops {
                for &c in &b.lp(lp).coedges {
                    let c = b.coedge(c);
                    (c.edge.index(), c.reversed).put(&mut w);
                    c.pcurve.put(&mut w);
                }
            }
        }
        w.0
    }

    #[test]
    fn a_boolean_repeated_on_the_same_solids_gives_the_same_solid_to_the_last_bit() {
        // Each operation once with nothing kept, then all three again in turn, each taking the
        // traces the others made: `traced` holds every kept trace to the trace made again, and
        // each result must be the first to the bit.
        let ops = [
            boolean::Op::Intersection,
            boolean::Op::Union,
            boolean::Op::Difference,
        ];
        for seed in 1..=3 {
            let (a, b) = tube(seed);
            let first: Vec<Vec<u8>> = ops
                .iter()
                .map(|&op| {
                    forget(&a);
                    forget(&b);
                    let r = boolean::boolean(&a, &b, op).unwrap();
                    assert!(measure::volume(&r) > 0.0, "seed {seed}, {op:?}");
                    geometry(&r)
                })
                .collect();
            let was = hits();
            for (op, want) in ops.iter().zip(&first) {
                let again = boolean::boolean(&a, &b, *op).unwrap();
                assert!(geometry(&again) == *want, "seed {seed}, {op:?}");
            }
            assert!(hits() >= was + ops.len(), "seed {seed} kept no trace");
            // The traces are kept on the first operand's faces, for the second's: the operands
            // swapped trace the other way round, and take none of them.
            assert!(kept(&a) > 0 && kept(&b) == 0, "seed {seed}");
            let was = hits();
            boolean::boolean(&b, &a, boolean::Op::Union).unwrap();
            assert_eq!(hits(), was, "seed {seed}");
            assert!(kept(&b) > 0, "seed {seed}");
        }
    }

    #[test]
    fn a_face_keeps_few_traces_and_none_against_a_face_that_is_gone() {
        let (a, b) = tube(1);
        forget(&a);
        boolean::intersection(&a, &b).unwrap();
        let one = kept(&a);
        assert!(one > 0);
        // The same box again, with faces of its own: as many traces again.
        let (_, again) = tube(1);
        let r = boolean::intersection(&a, &again).unwrap();
        assert_eq!(kept(&a), 2 * one);
        // Once that box and the result, which shares its faces' memos, are gone, the next trace
        // the faces make drops what they kept against it.
        drop((again, r));
        boolean::intersection(&a, &b).unwrap();
        assert_eq!(kept(&a), one);
        // However many solids a face is traced against, it keeps at most `MOST` traces.
        let others: Vec<_> = (0..MOST + 2)
            .map(|_| {
                let (_, other) = tube(1);
                boolean::intersection(&a, &other).unwrap();
                other
            })
            .collect();
        for f in a.face_ids() {
            assert!(a.memo(f).meetings.lock().unwrap().0.len() <= MOST);
        }
        assert!(kept(&a) > one);
        drop(others);
    }

    #[test]
    fn a_trace_is_given_again_only_for_the_same_faces_surfaces_region_and_seeds() {
        use crate::{
            boolean::{csi::signed_distance, ssi},
            ctx::Ctx,
            math::Transform,
            topo::FaceId,
        };
        // A torus off a cylinder's axis passes through its wall twice: two loops, each traced
        // only from a seed on it.
        let at = |x: f64, y: f64, z: f64| Frame::new(Vec3::new(x, y, z), Vec3::Z, Vec3::X).unwrap();
        let can = primitive::cylinder(&at(0.0, 0.0, -5.0), 3.0, 10.0, "c").unwrap();
        let ring = primitive::torus(&at(1.0, 0.5, 0.0), 3.0, 1.0, "r").unwrap();
        let face = |b: &crate::topo::Brep, cyl: bool| -> FaceId {
            b.face_ids()
                .find(|&f| matches!(b.face(f).surface, Surface::Cylinder(_)) == cyl)
                .unwrap()
        };
        let (side, tube) = (face(&can, true), face(&ring, false));
        let (sa, sb) = (&can.face(side).surface, &ring.face(tube).surface);
        // Points of both surfaces: where the union's edges run along both.
        let union = boolean::union(&can, &ring).unwrap();
        let on: Vec<Point3> = union
            .edge_ids()
            .filter_map(|e| {
                let e = union.edge(e);
                let p = e.curve.as_ref()?.eval(0.5 * (e.range.0 + e.range.1));
                (signed_distance(sa, p).abs() <= 1e-9 && signed_distance(sb, p).abs() <= 1e-9)
                    .then_some(p)
            })
            .collect();
        let first = on[0];
        let far = on
            .iter()
            .copied()
            .max_by(|p, q| p.dist(first).total_cmp(&q.dist(first)))
            .unwrap();
        assert!(far.dist(first) > 1.0);
        let region = Aabb {
            min: Vec3::new(-6.0, -6.0, -6.0),
            max: Vec3::new(6.0, 6.0, 6.0),
        };
        let faces = Faces {
            a: can.memo(side),
            b: ring.held_memo(tube),
        };
        let swapped = Faces {
            a: ring.memo(tube),
            b: can.held_memo(side),
        };
        let bits = |r: Result<ssi::Ssi>| match r.unwrap() {
            ssi::Ssi::Curves { curves, points } => {
                let mut w = Writer::default();
                for c in &curves {
                    c.curve.put(&mut w);
                    c.range.put(&mut w);
                }
                points.put(&mut w);
                w.0
            }
            ssi::Ssi::Coincident => Vec::new(),
        };
        let traced = |faces: Faces, a: &Surface, b: &Surface, region: &Aabb, seed: Point3| {
            bits(ssi::intersect_in(
                &Ctx::NONE,
                Some(faces),
                a,
                b,
                region,
                &mut || vec![seed],
            ))
        };
        forget(&can);
        forget(&ring);
        let once = traced(faces, sa, sb, &region, first);
        assert_eq!(kept(&can), 1);
        // The same inputs are given again; each other input is traced and kept anew.
        let was = hits();
        assert!(traced(faces, sa, sb, &region, first) == once);
        assert_eq!(hits(), was + 1);
        let other = traced(faces, sa, sb, &region, far);
        assert!(other != once, "the seeds choose the loops");
        let wider = Aabb {
            min: Vec3::new(-7.0, -6.0, -6.0),
            ..region
        };
        traced(faces, sa, sb, &wider, first);
        // A surface a hair away, as a face that took the memo of one a hair from it has.
        let mut moved = can.clone();
        moved.transform(&Transform::translation(Vec3::new(1e-12, 0.0, 0.0)));
        traced(faces, &moved.face(side).surface, sb, &region, first);
        assert_eq!(hits(), was + 1);
        assert_eq!(kept(&can), 4);
        // Swapped, the faces keep their own on the torus's face.
        traced(swapped, sb, sa, &region, first);
        assert_eq!(hits(), was + 1);
        assert_eq!(kept(&ring), 1);
    }
}
