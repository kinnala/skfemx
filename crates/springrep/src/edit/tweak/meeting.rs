//! A draft of a convex polyhedron standing on its neutral plane, built outright where its walls
//! lean until faces meet, as the polyhedron the moved planes and the kept ones bound.
//!
//! Let the solid `K` be convex, every face a plane, so `K` is the intersection of its faces'
//! half-spaces `H_f` (each face lies in a supporting plane of `K`'s corners). Let one face `B` that
//! is not drafted lie on the neutral plane `N`, facing against the pull `k`, so `K` lies on the
//! side `β = (p − o)·k ≥ 0`. A drafted face turns about its hinge line in `N`, its outward normal
//! running from `n₀ = ℓ cos φ₀ + k sin φ₀` to `n₁ = ℓ cos a + k sin a` (`ℓ` level, `a` the draft
//! angle) through the pencil of planes on the hinge ([`super::through::pencil`]), so through every
//! `φ` between, `φ` rising where `φ₀ < a < π/2`. Write `P(s)` for the intersection of the
//! half-spaces a share `s` of the way along.
//!
//! 1. `P(s)` shrinks as `s` grows. A point at `p − h = αℓ + βk + γ(ℓ × k)` from the hinge `h`
//!    lies in the drafted half-space at `φ` where `α cos φ + β sin φ ≤ 0`, that is
//!    `α ≤ −β tan φ`. Where `β ≥ 0` (all of `P(s)`, inside `B`'s half-space) that bound only
//!    tightens as `φ` grows in `(−π/2, π/2)`, so each drafted half-space, cut to `β ≥ 0`, holds
//!    every later one, and the kept ones stay.
//! 2. `P(s) ∩ N = B` for every `s`: on `N`, `β = 0`, and whether a point lies in a drafted
//!    half-space reads `α ≤ 0`, whatever `φ`.
//! 3. No drafted face closes. Each meets `B` along an edge `e` of `K`; a point inside `e` lies on
//!    the drafted plane and on `N`, and strictly inside every other face's half-space at `s = 0`,
//!    so by 2 at every `s`. Near it `P(s)` is the wedge between `N` and the drafted plane, of
//!    angle `π/2 − φ > 0`, and the face keeps a polygon.
//! 4. A kept face closes for good: its polygon is `P(s)` on its fixed plane, which shrinks by 1.
//!
//! So following the faces from `K` to the draft, as [`super::through`] does, closes only kept
//! faces and never opens one again: the draft is `P(1)`, every face of `K` that keeps a polygon of
//! it, the rest closed. Each such polygon is its plane's square clipped by every other half-space
//! (I. E. Sutherland and G. W. Hodgman, "Reentrant polygon clipping", Communications of the ACM 17,
//! 1974, pp. 32–42), and each corner is where exactly three of the planes meet, solved from those
//! three. Where a corner lies near a fourth plane, or two near each other, closings the follow
//! makes one would tell, so the draft is left to it; so it is where anything above fails to hold.

use crate::hash::HashMap;

use super::{affine_on, plane_of};
use crate::{
    check,
    geom::{Curve, Line, Plane, Surface},
    math::{Frame, Point3, Vec3},
    tol,
    topo::{Brep, CoedgeSpec, EdgeId, FaceId, VertexId},
};

/// How near a corner may come to a plane not through it, or to another corner, before the draft is
/// left to the follow: twice the length at which the follow takes an edge to have closed.
const CLEAR: f64 = 20.0 * tol::LINEAR;

/// How far from a common line three planes' normals must be for their corner to be solved from
/// them: the triple product of the unit normals, which divides the solution.
const SPREAD: f64 = 1e-4;

/// The most faces a solid drafted outright may have: every face is clipped by every other.
const MOST_FACES: usize = 64;

#[cfg(test)]
thread_local! {
    /// How many drafts this thread has built outright.
    static BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Whether this thread's drafts are all followed, so tests reach the follow itself.
    static FOLLOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a draft may be built outright. Always, outside a test.
pub(super) fn allowed() -> bool {
    #[cfg(test)]
    if FOLLOW.with(|f| f.get()) {
        return false;
    }
    true
}

/// What `f` gives with every draft in it followed.
#[cfg(test)]
pub(super) fn followed<T>(f: impl FnOnce() -> T) -> T {
    FOLLOW.with(|g| g.set(true));
    let out = f();
    FOLLOW.with(|g| g.set(false));
    out
}

/// A plane bounding the draft: its outward unit normal and a point on it.
#[derive(Clone, Copy)]
struct Bound {
    n: Vec3,
    o: Point3,
}

impl Bound {
    /// How far `p` lies outside the plane, negative inside.
    fn side(&self, p: Point3) -> f64 {
        self.n.dot(p - self.o)
    }
}

/// `b` with the planar faces of `moved` on their new planes ([`super::draft`]'s frames, tilted by
/// `angle` about where each meets `neutral`), built as the polyhedron the planes bound where the
/// module's proof holds; `None` where it does not, and the draft is followed.
pub(super) fn drafted(
    b: &Brep,
    moved: &HashMap<FaceId, Frame>,
    neutral: &Frame,
    angle: f64,
) -> Option<Brep> {
    if moved.is_empty()
        || !(angle > 0.0 && angle < std::f64::consts::FRAC_PI_2)
        || b.has_tolerances()
        || b.solid_ids().count() != 1
        || b.shell_ids().count() != 1
        || b.face_count() > MOST_FACES
    {
        return None;
    }
    let k = neutral.z;
    let faces: Vec<FaceId> = b.face_ids().collect();
    let mut old = Vec::with_capacity(faces.len());
    let mut new = Vec::with_capacity(faces.len());
    for &f in &faces {
        let face = b.face(f);
        let fr = plane_of(&face.surface)?;
        if face.loops.len() != 1 {
            return None;
        }
        let sense = |z: Vec3| if face.reversed { -z } else { z };
        let n = sense(fr.z);
        old.push(Bound { n, o: fr.origin });
        new.push(match moved.get(&f) {
            Some(to) => {
                let m = sense(to.z);
                // The draft turns the face towards the pull, short of level with it (1).
                if m.dot(k) <= n.dot(k) {
                    return None;
                }
                Bound { n: m, o: to.origin }
            }
            None => old[old.len() - 1],
        });
    }
    let points: Vec<Point3> = b.vertex_ids().map(|v| b.vertex(v).point).collect();
    if b.edge_ids()
        .any(|e| !matches!(b.edge(e).curve, Some(Curve::Line(_))))
    {
        return None;
    }
    // Convex: every corner on the inner side of every face's plane.
    if old
        .iter()
        .any(|h| points.iter().any(|&p| h.side(p) > tol::LINEAR))
    {
        return None;
    }
    let loop_edges = |f: FaceId| -> Vec<EdgeId> {
        let lp = b.face(f).loops[0];
        b.lp(lp).coedges.iter().map(|&c| b.coedge(c).edge).collect()
    };
    let corners = |f: FaceId| loop_edges(f).into_iter().map(|e| b.edge(e).start);
    // The kept face on the neutral plane, facing against the pull.
    let base = faces.iter().position(|&f| {
        !moved.contains_key(&f)
            && old[f.index()].n.dot(k) <= -1.0 + tol::ANGULAR
            && corners(f).all(|v| (b.vertex(v).point - neutral.origin).dot(k).abs() <= tol::LINEAR)
    })?;
    // Every drafted face meets it along an edge (3).
    let under = loop_edges(faces[base]);
    if moved
        .keys()
        .any(|&f| !loop_edges(f).iter().any(|e| under.contains(e)))
    {
        return None;
    }
    polyhedron(b, &faces, &new, moved, &points, base)
}

/// The polyhedron the planes `bounds` (one for each of `faces` of `b`, in order) bound, within the
/// ball about `points` (the corners of a convex solid holding it): each face of `b` that keeps a
/// polygon, on its new plane where `moved` gives one; `None` unless every corner is where exactly
/// three planes meet, clear of the others and of every other corner, and unless the face `base`
/// and those `moved` all keep one.
fn polyhedron(
    b: &Brep,
    faces: &[FaceId],
    bounds: &[Bound],
    moved: &HashMap<FaceId, Frame>,
    points: &[Point3],
    base: usize,
) -> Option<Brep> {
    let centre = points.iter().fold(Vec3::ZERO, |acc, &p| acc + p) / points.len() as f64;
    let reach = points.iter().map(|p| p.dist(centre)).fold(0.0, f64::max) + 1.0;
    // Each face's polygon as the planes at its corners, counter-clockwise about its outward normal.
    let mut rings: Vec<Vec<[usize; 3]>> = Vec::with_capacity(faces.len());
    for (i, h) in bounds.iter().enumerate() {
        let x = h.n.any_perpendicular();
        let y = h.n.cross(x);
        let o = centre - h.n * h.side(centre);
        // Counter-clockwise about `n`, as `x × y = n`.
        let mut ring: Vec<Point3> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .map(|&(u, v)| o + x * (u * reach) + y * (v * reach))
            .collect();
        for (j, g) in bounds.iter().enumerate() {
            if j == i || ring.is_empty() {
                continue;
            }
            let side = |p: Point3| g.side(p);
            let mut kept = Vec::with_capacity(ring.len() + 1);
            for m in 0..ring.len() {
                let (p, q) = (ring[m], ring[(m + 1) % ring.len()]);
                let (hp, hq) = (side(p), side(q));
                if hp <= 0.0 {
                    kept.push(p);
                }
                if (hp < 0.0 && hq > 0.0) || (hp > 0.0 && hq < 0.0) {
                    kept.push(p + (q - p) * (hp / (hp - hq)));
                }
            }
            ring = kept;
        }
        let mut keys: Vec<[usize; 3]> = Vec::with_capacity(ring.len());
        for p in ring {
            let mut on = bounds
                .iter()
                .enumerate()
                .filter(|(_, g)| g.side(p).abs() <= CLEAR)
                .map(|(j, _)| j);
            let key = [on.next()?, on.next()?, on.next()?];
            if on.next().is_some() || !key.contains(&i) {
                return None;
            }
            if keys.last() != Some(&key) {
                keys.push(key);
            }
        }
        if keys.len() > 1 && keys.first() == keys.last() {
            keys.pop();
        }
        rings.push(keys);
    }
    // A face's polygon is a polygon of three corners or more, or nothing: it closed.
    if rings.iter().any(|r| (1..3).contains(&r.len())) {
        return None;
    }
    // The faces that cannot close (3) have not.
    if (0..faces.len()).any(|i| rings[i].is_empty() && (i == base || moved.contains_key(&faces[i])))
    {
        return None;
    }
    let mut out = Brep::new();
    let mut corner: HashMap<[usize; 3], VertexId> = HashMap::default();
    let mut placed: Vec<Point3> = Vec::new();
    for key in rings.iter().flatten() {
        if corner.contains_key(key) {
            continue;
        }
        let p = solve(key.map(|j| bounds[j]), centre)?;
        let clear = bounds
            .iter()
            .enumerate()
            .all(|(j, g)| key.contains(&j) || g.side(p) < -CLEAR)
            && placed.iter().all(|q| q.dist(p) > CLEAR);
        if !clear {
            return None;
        }
        placed.push(p);
        corner.insert(*key, out.add_vertex(p));
    }
    // Each edge between two corners that share two planes, laid from the corner made first, and
    // the faces whose loops run it each way.
    let mut edges: HashMap<(VertexId, VertexId), (EdgeId, Line, [usize; 2])> = HashMap::default();
    let mut kept = Vec::new();
    for (i, ring) in rings.iter().enumerate() {
        if ring.is_empty() {
            continue;
        }
        let face = b.face(faces[i]);
        let surface = match moved.get(&faces[i]) {
            Some(&frame) => Surface::Plane(Plane { frame }),
            None => face.surface.clone(),
        };
        let frame = plane_of(&surface)?;
        let id = out.add_face(surface, face.reversed, face.names.clone());
        let mut specs = Vec::with_capacity(ring.len());
        for m in 0..ring.len() {
            let (p, q) = (ring[m], ring[(m + 1) % ring.len()]);
            if p.iter().filter(|j| q.contains(j)).count() != 2 {
                return None;
            }
            let (s, t) = (corner[&p], corner[&q]);
            let key = (s.min(t), s.max(t));
            let entry = match edges.get_mut(&key) {
                Some(entry) => entry,
                None => {
                    let (line, len) =
                        Line::through(out.vertex(key.0).point, out.vertex(key.1).point)?;
                    let e = out.add_edge(Curve::Line(line.clone()), (0.0, len), key.0, key.1);
                    edges.entry(key).or_insert((e, line, [0, 0]))
                }
            };
            let reversed = key.0 != s;
            entry.2[usize::from(reversed)] += 1;
            specs.push(CoedgeSpec {
                edge: entry.0,
                reversed,
                pcurve: affine_on(&frame, &entry.1),
            });
        }
        out.add_loop(id, specs);
        kept.push(id);
    }
    // A closed surface: every edge run once each way, and V − E + F = 2.
    if edges.values().any(|e| e.2 != [1, 1]) || corner.len() + kept.len() != edges.len() + 2 {
        return None;
    }
    let shell = out.add_shell(kept);
    out.add_solid(vec![shell]);
    out.pair_radial();
    if !check::check(&out).is_empty() {
        return None;
    }
    #[cfg(test)]
    BUILT.with(|n| n.set(n.get() + 1));
    Some(out)
}

/// The point where the three planes meet, by Cramer's rule from `near` and once more from that
/// point, for the steps the first left (iterative refinement, as in N. J. Higham, *Accuracy and
/// Stability of Numerical Algorithms*, 2nd ed., 2002, §12.1); `None` where their normals lie too
/// near a common plane for it to be well placed.
fn solve([a, b, c]: [Bound; 3], near: Point3) -> Option<Point3> {
    let (bc, ca, ab) = (b.n.cross(c.n), c.n.cross(a.n), a.n.cross(b.n));
    let det = a.n.dot(bc);
    if det.abs() < SPREAD {
        return None;
    }
    let step = |p: Point3| p - (bc * a.side(p) + ca * b.side(p) + ab * c.side(p)) / det;
    Some(step(step(near)))
}

#[cfg(test)]
mod tests {
    use crate::{
        check,
        edit::{
            draft,
            local::{assert_same, general},
        },
        math::{Frame, Vec2, Vec3},
        measure,
        profile::Profile,
        sweep,
        topo::{Brep, FaceId, FaceName},
    };

    /// What `f` gives, and how many drafts in it were built outright.
    fn counted<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let before = super::BUILT.with(|n| n.get());
        let out = f();
        (out, super::BUILT.with(|n| n.get()) - before)
    }

    /// The box `w × d × h` standing on `frame`, its walls named `u_min`, `u_max`, `v_min` and
    /// `v_max`.
    fn block(frame: &Frame, w: f64, d: f64, h: f64) -> Brep {
        sweep::extrude(&Profile::rect(Vec2::ZERO, w, d), frame, h, "box").unwrap()
    }

    fn face(b: &Brep, name: &str) -> FaceId {
        let n = FaceName::new("box", name);
        b.face_ids()
            .find(|&f| b.face(f).names.contains(&n))
            .unwrap()
    }

    /// A number in `[0, 1)` from a linear congruential generator (Knuth, *The Art of Computer
    /// Programming*, vol. 2, §3.3.4, MMIX's constants).
    fn next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    // One wall of a box w × d × h leaning in by `a` about its foot, past the far wall below the
    // top: the box is the prism on the triangle of base w and height w / tan a, d deep.
    #[test]
    fn a_wall_leaning_past_the_far_one_leaves_a_prism() {
        let (w, d, h, a) = (4.0, 6.0, 5.0, 1.2_f64);
        let b = block(&Frame::WORLD, w, d, h);
        let (out, direct) = counted(|| draft(&b, &[face(&b, "u_min")], &Frame::WORLD, a));
        let out = out.unwrap();
        assert_eq!(direct, 1);
        assert!(check::check(&out).is_empty());
        assert_eq!(out.face_count(), 5);
        let want = d * w * w / a.tan() / 2.0;
        assert!((measure::volume(&out) - want).abs() <= 1e-9 * want);
    }

    /// The volume of the prism `h` tall on the convex polygon `pts` (counter-clockwise), the walls
    /// on the edges `drafted` leaning in by `angle` about their feet, from its sections: at height
    /// `z` the polygon cut by each drafted edge's line moved in by `z tan angle`, its area by the
    /// shoelace formula, integrated by Simpson's rule over 20000 steps (exact on each stretch where
    /// the section's area is one quadratic, as it is between the heights where its sides change).
    fn sliced(pts: &[Vec2], drafted: &[usize], angle: f64, h: f64) -> f64 {
        let area = |z: f64| {
            let mut ring = pts.to_vec();
            for &i in drafted {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                let along = b - a;
                let inward = Vec2::new(-along.y, along.x) / along.norm();
                let side = |q: Vec2| z * angle.tan() - inward.dot(q - a);
                let mut kept = Vec::new();
                for m in 0..ring.len() {
                    let (p, q) = (ring[m], ring[(m + 1) % ring.len()]);
                    let (sp, sq) = (side(p), side(q));
                    if sp <= 0.0 {
                        kept.push(p);
                    }
                    if (sp < 0.0 && sq > 0.0) || (sp > 0.0 && sq < 0.0) {
                        kept.push(p + (q - p) * (sp / (sp - sq)));
                    }
                }
                ring = kept;
            }
            (0..ring.len())
                .map(|m| {
                    let (p, q) = (ring[m], ring[(m + 1) % ring.len()]);
                    p.x * q.y - q.x * p.y
                })
                .sum::<f64>()
                / 2.0
        };
        let n = 20000;
        let step = h / n as f64;
        let inner: f64 = (1..n)
            .map(|k| area(k as f64 * step) * if k % 2 == 1 { 4.0 } else { 2.0 })
            .sum();
        (area(0.0) + inner + area(h)) * step / 3.0
    }

    // Random boxes and prisms on convex polygons, half of them placed anywhere, with random walls
    // leaning in by random angles, most far enough to close their tops: wherever the draft is built
    // outright, it has the volume its sections give, and it is the solid the general way follows
    // the faces to, where that gets there. The general way may leave an edge split in two along
    // one line, and fails now and then where the faces' meetings change in an order it cannot
    // follow; the solid built outright is the one the module proves.
    #[test]
    fn drafts_built_outright_match_their_sections_and_the_followed_ones() {
        let mut state = 0x5eed_d4af_u64;
        let (mut outright, mut followed) = (0, 0);
        let trials = 160;
        for trial in 0..trials {
            let mut r = || next(&mut state);
            let o = Vec3::new(r() - 0.5, r() - 0.5, r() - 0.5) * 100.0;
            let z = Vec3::new(r() - 0.5, r() - 0.5, r() - 0.5);
            let x = Vec3::new(r() - 0.5, r() - 0.5, r() - 0.5);
            let frame = match trial % 2 {
                0 => Frame::WORLD,
                _ => Frame::new(o, z, x).unwrap(),
            };
            let h = 2.0 + 4.0 * r();
            let angle = 0.6 + 0.9 * r();
            // A box, or a prism on a polygon whose corners lie round a circle, each at least a
            // tenth of a turn past the last.
            let pts: Vec<Vec2> = if trial % 4 < 2 {
                let (w, d) = (3.0 + 7.0 * r(), 3.0 + 7.0 * r());
                [(0.0, 0.0), (w, 0.0), (w, d), (0.0, d)]
                    .iter()
                    .map(|&(x, y)| Vec2::new(x, y))
                    .collect()
            } else {
                let sides = 3 + (r() * 5.0) as usize;
                let radius = 3.0 + 3.0 * r();
                let spare = std::f64::consts::TAU * (1.0 - 0.1 * sides as f64);
                let mut cuts: Vec<f64> = (0..sides).map(|_| r() * spare).collect();
                cuts.sort_by(f64::total_cmp);
                cuts.iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let t = c + std::f64::consts::TAU * 0.1 * i as f64;
                        Vec2::new(radius * t.cos(), radius * t.sin())
                    })
                    .collect()
            };
            let names: Vec<String> = (0..pts.len()).map(|i| format!("e{i}")).collect();
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let b = sweep::extrude(&Profile::polygon(&pts, &refs), &frame, h, "box").unwrap();
            let pick = 1 + (r() * ((1 << pts.len()) - 1) as f64) as usize;
            let drafted: Vec<usize> = (0..pts.len()).filter(|i| pick & (1 << i) != 0).collect();
            let faces: Vec<FaceId> = drafted.iter().map(|&i| face(&b, &names[i])).collect();
            let (fast, direct) = counted(|| draft(&b, &faces, &frame, angle));
            if direct == 0 {
                continue;
            }
            outright += 1;
            let fast = fast.unwrap();
            assert!(check::check(&fast).is_empty());
            let want = sliced(&pts, &drafted, angle, h);
            let got = measure::volume(&fast);
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "{trial}: {got} against {want}"
            );
            let Ok(slow) = general(|| draft(&b, &faces, &frame, angle)) else {
                continue;
            };
            followed += 1;
            let names =
                |s: &Brep| -> Vec<_> { s.face_ids().map(|f| s.face(f).names.clone()).collect() };
            assert_eq!(names(&fast), names(&slow));
            let count = |s: &Brep| (s.edge_ids().count(), s.vertex_ids().count());
            let ((fe, fv), (se, sv)) = (count(&fast), count(&slow));
            if (fe, fv) == (se, sv) {
                assert_same(&fast, &slow);
            } else {
                // Each edge split in two adds a vertex and an edge, and leaves the solid as it is.
                assert!(
                    se > fe && se - fe == sv - fv,
                    "{trial}: {fe}, {fv} against {se}, {sv}"
                );
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b;
                assert!(close(measure::volume(&slow), got));
                assert!(close(measure::area(&slow), measure::area(&fast)));
            }
        }
        assert!(
            outright >= trials / 3 && followed >= outright / 2,
            "{outright} of {trials} built outright, {followed} of them followed"
        );
    }

    // The draft is followed wherever the proof does not hold: the neutral plane off the base, a
    // wall leaning out, a solid that is not convex.
    #[test]
    fn drafts_outside_the_proof_are_followed() {
        let b = block(&Frame::WORLD, 4.0, 6.0, 5.0);
        let wall = [face(&b, "u_min")];
        let raised = Frame::WORLD.translated(Vec3::Z);
        let (_, direct) = counted(|| draft(&b, &wall, &raised, 1.2));
        assert_eq!(direct, 0);
        let (_, direct) = counted(|| draft(&b, &wall, &Frame::WORLD, -1.2));
        assert_eq!(direct, 0);
        let pts: Vec<Vec2> = [
            (0.0, 0.0),
            (6.0, 0.0),
            (6.0, 2.0),
            (2.0, 2.0),
            (2.0, 6.0),
            (0.0, 6.0),
        ]
        .iter()
        .map(|&(x, y)| Vec2::new(x, y))
        .collect();
        let names = ["e0", "e1", "e2", "e3", "e4", "e5"];
        let l = sweep::extrude(&Profile::polygon(&pts, &names), &Frame::WORLD, 4.0, "box").unwrap();
        let (_, direct) = counted(|| draft(&l, &[face(&l, "e0")], &Frame::WORLD, 1.3));
        assert_eq!(direct, 0);
    }
}
