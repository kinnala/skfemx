//! Where a point lies against an affine image of a solid, from the solid it is the image of.
//!
//! [`crate::edit::affine`] records, with the image it builds, the solid `S` it mapped and the map
//! `A(x) = m·x + t`, composed through earlier maps back to a solid that is no image. `S` keeps its
//! own faces, planes and quadrics that rays meet in closed form, while the image's are, under a
//! map that is no similarity, rational splines that must be meshed and searched. A point `p` is
//! mapped back to `q` with an inverse of `m` and classified against `S`, where that is proved to
//! give the answer the image would.
//!
//! **Why it holds.** Let `S′` be the image as built. Its vertices, curves and surfaces are those
//! of `S` mapped by `A`, exactly but for rounding: under a similarity each moved as it stands,
//! keeping its kind, and `A` then the similarity that moved it; under any other map planes and
//! lines map to planes and lines, conics and surfaces of revolution to the images of their exact
//! rational forms, extrusions and ruled surfaces to those of their mapped curves, splines by their
//! control points. `edit::affine` records `S` only where the image holds that geometry as built,
//! unmoved by healing. So the boundary of `S′` lies within [`BUILT`] times the image's size of
//! `A(∂S)`, and the two bound the same set away from that band. An invertible affine map is a
//! homeomorphism of space, so `A` maps the inside of `S` onto the inside of `A(S)`, whatever the
//! sign of its determinant: a mirror turns the faces' orientations over, which the image's faces
//! carry, but not which side of the boundary a point is on.
//!
//! Take `s ≤ |m·x| / |x|` for every `x` (see [`Preimage::certified`]), and `e = A(q) − p`, the
//! residual of the computed `q`, its length bounded with its rounding. For any `y` on `∂S`,
//! `|p − A(y)| ≥ |m·(q − y)| − |e| ≥ s·|q − y| − |e|`. So if `q` lies farther than
//! `ρ = (R + |e|) / s` from `∂S`, then `p` lies farther than `R` from `A(∂S)`; and as `A(q)` lies
//! within `|e| < R` of `p`, the segment between them meets no boundary, and `p` is in `A(S)`
//! exactly where `q` is in `S`.
//!
//! `R` is twice the image's widest tolerance plus the construction's rounding. [`Rays::holds`] on
//! the image says a point is on its boundary only where some face's domain locates it within that
//! tolerance, which puts it that near the boundary; farther out, its rays' parity says whether the
//! image holds the point. So for a point farther than `R` the general path answers what `S` says
//! of `q`, or nothing. `ρ` is also kept at least twice the widest tolerance of `S`, so that `q` is
//! no point that `S`'s own rays leave undecided for lying on its boundary; `S` then answers by
//! [`Rays::parity`], the general path there. A point this does not settle (nearer the boundary,
//! or one `S` leaves undecided) takes the general path on the image, which also gives a point on
//! the boundary its meaning. The image's seeds, a mesh of its rational faces and the costliest
//! part of preparing its rays, are built only then (see `Rays::puts_off_seeds`): a point settled
//! here needs none of them, and `R` takes the image's widest tolerance from its edges and
//! vertices, as its seeds do.
//!
//! Whether `q` lies farther than `ρ` from `∂S` is settled conservatively by [`Rays::clear`]:
//! only faces with a cell that near can come that near, and each is ruled out by a lower bound on
//! the distance to its whole surface, in closed form for a plane, cylinder, cone, sphere and ring
//! torus, and from the boxes of a spline's pieces. Any doubt leaves the point to the general path.

use super::{Cell, Rays, clear_of};
use crate::{
    edit::Affine,
    geom::Surface,
    math::{Aabb, Frame, Point3, Vec3},
    mesh::bvh::{box_gap, on_triangle},
    topo::{Brep, FaceId},
};

/// The rounding of building an image, as a share of its size: each control point, vertex and
/// frame of the image is a handful of operations on the source's, each within a few units in the
/// last place, and a rational surface or curve with positive weights lies in the hull of its
/// control points, so stays as near the exact image as they do. This allows 10⁵ times that.
const BUILT: f64 = 1e-11;

/// The rounding allowed for a few operations on numbers of magnitude one, generously: a sum of
/// three products is within about 4·10⁻¹⁶ of its value per unit of the sum of their magnitudes.
const ROUND: f64 = 1e-14;

/// The solid an arena is an affine image of, and the map, with what the proof needs of it.
pub(crate) struct Preimage {
    source: Brep,
    forward: Affine,
    /// An approximate inverse of `forward.m`; only its use below needs to hold, not its accuracy.
    back: [[f64; 3]; 3],
    /// A lower bound on `|m·x| / |x|`, the smallest singular value of `m`.
    shrink: f64,
    /// An upper bound on the Frobenius norm of `m`, so on its largest singular value.
    norm: f64,
    /// The image's construction rounding is within `built.0·L + built.1` of the exact image, `L`
    /// a bound on the length of the source's points (see [`Preimage::of`]).
    built: (f64, f64),
    /// Each map built so far moves a point by at most `chain.0·L + chain.1` from the origin, and
    /// stretches a distance at most `chain.0` times over.
    chain: (f64, f64),
}

/// An upper bound on the Frobenius norm of `a`, so on its largest singular value.
fn frobenius(a: &[[f64; 3]; 3]) -> f64 {
    a.iter().flatten().map(|v| v * v).sum::<f64>().sqrt() * (1.0 + ROUND)
}

impl Preimage {
    /// What an image of `b` by `a` keeps of where it came from: `b` and `a`, or, where `b` is
    /// itself an image, its source and the two maps composed. `None` where the composed map is not
    /// certified invertible (see [`Preimage::certified`]).
    ///
    /// The construction's rounding builds up over the maps: one built at `k` moves the error of
    /// those before it by at most its norm `‖m_k‖`, and adds [`BUILT`] times the size of what it
    /// builds, which is at most `‖m_k‖` times the size before it plus `|t_k|`.
    pub(crate) fn of(b: &Brep, a: &Affine) -> Option<Preimage> {
        let n = frobenius(&a.m);
        let t = a.t.norm();
        // Before this map: the solid `b` is, how it was built, and how far its maps reach.
        let (source, forward, built, chain) = match b.arena().preimage.get() {
            Some(pre) => (&pre.source, pre.then(a), pre.built, pre.chain),
            None => (b, *a, (0.0, 0.0), (1.0, 0.0)),
        };
        let chain = (n * chain.0, n * chain.1 + t);
        let built = (
            n * built.0 + BUILT * chain.0,
            n * built.1 + BUILT * (chain.1 + 1.0),
        );
        Preimage::certified(source, forward, built, chain)
    }

    /// `source` and the map from it to its image, where the map's matrix is certified invertible:
    /// with `b` the computed inverse and `δ ≥ ‖b·m − I‖` (Frobenius, so above the 2-norm), each
    /// entry of `b·m` bounded with its rounding, `δ ≤ ½` gives, for every `x`,
    /// `(1 − δ)·|x| ≤ |x + (b·m − I)·x| = |b·m·x| ≤ ‖b‖·|m·x|`, so `|m·x| ≥ (1 − δ) / ‖b‖ · |x|`.
    /// `None` for a map that nearly flattens, where that does not certify it.
    fn certified(
        source: &Brep,
        forward: Affine,
        built: (f64, f64),
        chain: (f64, f64),
    ) -> Option<Preimage> {
        let m = forward.m;
        let det = forward.det();
        if !det.is_finite() || det == 0.0 || !forward.t.is_finite() {
            return None;
        }
        let cof = |i: usize, j: usize| {
            let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
            let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
            m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
        };
        // The inverse is the adjugate, the transposed cofactors, over the determinant.
        let back: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
        let mut defect = 0.0;
        for (i, j) in (0..9).map(|n| (n / 3, n % 3)) {
            let terms = (0..3).map(|k| back[i][k] * m[k][j]);
            let sum: f64 = terms.clone().sum();
            let size: f64 = terms.map(f64::abs).sum();
            let unit = if i == j { 1.0 } else { 0.0 };
            let e = (sum - unit).abs() + ROUND * (size + 1.0);
            defect += e * e;
        }
        let defect = defect.sqrt() * (1.0 + ROUND);
        let shrink = (1.0 - defect) / frobenius(&back) * (1.0 - ROUND);
        let norm = frobenius(&m);
        let finite = [shrink, norm, built.0, built.1, chain.0, chain.1]
            .iter()
            .all(|v| v.is_finite());
        (defect <= 0.5 && shrink > 0.0 && finite).then(|| Preimage {
            source: source.clone(),
            forward,
            back,
            shrink,
            norm,
            built,
            chain,
        })
    }

    /// The map from the source that `a` follows: `a` after this one's.
    fn then(&self, a: &Affine) -> Affine {
        let f = &self.forward;
        Affine {
            m: std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| a.m[i][k] * f.m[k][j]).sum())
            }),
            t: a.point(f.t),
        }
    }

    /// `p` mapped back, by the computed inverse.
    fn back(&self, p: Point3) -> Point3 {
        let w = p - self.forward.t;
        let r = self
            .back
            .map(|row| row[0] * w.x + row[1] * w.y + row[2] * w.z);
        Vec3::new(r[0], r[1], r[2])
    }
}

/// An image's preimage, ready to classify mapped-back points against.
pub(super) struct Mapped<'a> {
    pre: &'a Preimage,
    source: Rays<'a>,
    /// `R`: how far from the image's boundary its general path can say a point is on it, with the
    /// image's construction rounding.
    image_band: f64,
    /// How near its boundary the source's rays may leave a point undecided.
    source_band: f64,
}

impl<'a> Mapped<'a> {
    /// `None` where the source has no rays, or no finite size. `image_widest` is the widest
    /// tolerance of the image's edges and vertices, the one its seeds keep.
    pub(super) fn new(pre: &'a Preimage, image_widest: f64) -> Option<Mapped<'a>> {
        let source = Rays::new(&pre.source).ok()?;
        let s = source.seeds();
        // The source lies within its cells' box, widened by the deflection.
        let size = (0..3)
            .map(|k| s.reach.min[k].abs().max(s.reach.max[k].abs()))
            .fold(0.0, f64::max)
            + s.deflection
            + s.widest;
        // A point of the source is no farther than this from the origin.
        let length = size * 3f64.sqrt();
        let built = (pre.built.0 * length + pre.built.1) * (1.0 + 1e-9);
        let image_band = 2.0 * image_widest + built;
        let source_band = 2.0 * s.widest + BUILT * (size + 1.0);
        (image_band.is_finite() && source_band.is_finite()).then_some(Mapped {
            pre,
            source,
            image_band,
            source_band,
        })
    }

    /// Whether the image holds `p`, where the source settles it as the image's general path would
    /// (see the module's notes); `None` where it does not.
    pub(super) fn settles(&self, p: Point3) -> Option<bool> {
        let q = self.pre.back(p);
        if !p.is_finite() || !q.is_finite() {
            return None;
        }
        let a = &self.pre.forward;
        let e = a.point(q) - p;
        // The residual's own rounding: a few operations on each of its terms.
        let off =
            e.norm() + 10.0 * ROUND * (self.pre.norm * q.norm() + a.t.norm() + p.norm() + e.norm());
        let rho = ((self.image_band + off) / self.pre.shrink).max(self.source_band) * (1.0 + ROUND);
        if !rho.is_finite() || !self.source.clear(q, rho) {
            return None;
        }
        self.source.parity(q)
    }
}

impl Rays<'_> {
    /// Whether `q` lies farther than `r` from every face and edge of the arena. A face lies within
    /// the deflection of its cells, and an edge within the widest tolerance of the faces it
    /// bounds, so a face or edge that near `q` has a cell within `r` and [`Rays::on_face_reach`]
    /// of it: each such face is ruled out by its surface lying farther than `r` and the widest
    /// tolerance from `q`, which keeps the face, and the edges within that tolerance of it, more
    /// than `r` away. False wherever that does not show it.
    pub(super) fn clear(&self, q: Point3, r: f64) -> bool {
        let seeds = self.seeds();
        let widest = seeds.widest;
        let reach = r + self.on_face_reach();
        let at = Aabb { min: q, max: q };
        let mut near = Vec::new();
        seeds.tree.within(&at, reach, &mut near);
        let boxes = seeds.tree.boxes();
        let mut asked: Vec<FaceId> = Vec::new();
        for &k in &near {
            let (f, cell) = &seeds.cells[k];
            if asked.contains(f) || box_gap(&boxes[k], &at) > reach {
                continue;
            }
            if let Cell::Tri(tri) = cell
                && q.dist(on_triangle(q, tri)) > reach
            {
                continue;
            }
            asked.push(*f);
            if !surface_clear(&self.b.face(*f).surface, q, r + widest) {
                return false;
            }
        }
        true
    }
}

/// Whether `q` lies farther than `r` from every point of surface `s`, by a lower bound on its
/// distance, allowing for rounding; false for a surface with none here.
///
/// A plane by the height above it. A cylinder, sphere, cone or torus by the point's place in its
/// meridian half plane, `(ρ, h)`, its distance from the axis and its height along it: two points
/// lie at least as far apart as their places, and every point of the surface has its place on the
/// meridian curve, a line `ρ = r`, a circle about the origin, the pair of lines a cone's
/// generators and their mirror images in the axis sweep, or a circle about `(major, 0)`. A torus
/// counts only where `major > |minor|`: then the surface is every point at `|minor|` from its
/// centre circle, and the distance from that circle being 1-Lipschitz, `q` lies at least the
/// difference of the two from the surface. A spline surface by [`clear_of`].
pub(super) fn surface_clear(s: &Surface, q: Point3, r: f64) -> bool {
    let need = |o: Point3, size: f64| r * (1.0 + 1e-9) + BUILT * (1.0 + q.norm() + o.norm() + size);
    // The point's place in a frame's meridian half plane, where the frame's axes are orthonormal.
    let place = |f: &Frame| -> Option<(f64, f64)> {
        let (x, y, z) = (f.x, f.y, f.z);
        let unit = |v: Vec3| (v.norm() - 1.0).abs() <= 1e-12;
        let square = |a: Vec3, b: Vec3| a.dot(b).abs() <= 1e-12;
        if !(unit(x) && unit(y) && unit(z) && square(x, y) && square(y, z) && square(z, x)) {
            return None;
        }
        let w = q - f.origin;
        let h = w.dot(z);
        Some(((w - z * h).norm(), h))
    };
    match s {
        Surface::Plane(p) => {
            let f = &p.frame;
            place(f).is_some_and(|(_, h)| h.abs() > need(f.origin, 0.0))
        }
        Surface::Cylinder(c) => place(&c.frame).is_some_and(|(rho, _)| {
            (rho - c.radius.abs()).abs() > need(c.frame.origin, c.radius.abs())
        }),
        Surface::Sphere(sp) => {
            let d = q.dist(sp.frame.origin);
            (d - sp.radius.abs()).abs() > need(sp.frame.origin, sp.radius.abs())
        }
        Surface::Cone(c) => place(&c.frame).is_some_and(|(rho, h)| {
            // Generators `(radius + v·sin a, v·cos a)` and their mirrors `(−radius − v·sin a, …)`.
            let (sin, cos) = c.half_angle.sin_cos();
            let d = ((rho - c.radius) * cos - h * sin)
                .abs()
                .min(((rho + c.radius) * cos + h * sin).abs());
            d > need(c.frame.origin, c.radius.abs() + rho + h.abs())
        }),
        Surface::Torus(t) => {
            t.major > t.minor.abs()
                && place(&t.frame).is_some_and(|(rho, h)| {
                    let d = ((rho - t.major).hypot(h) - t.minor.abs()).abs();
                    d > need(t.frame.origin, t.major + t.minor.abs())
                })
        }
        Surface::Nurbs(_) => clear_of(s, q, need(Point3::ZERO, 0.0)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Error, boolean,
        edit::affine,
        math::Transform,
        measure, mesh, primitive,
        rays::{Hit, Side, widest},
        topo::FaceId,
    };
    use std::sync::Arc;

    /// A fixed generator, uniform in `[0, 1)`.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn unit(&mut self) -> Vec3 {
            loop {
                let v = Vec3::new(
                    2.0 * self.next() - 1.0,
                    2.0 * self.next() - 1.0,
                    2.0 * self.next() - 1.0,
                );
                if v.norm() > 0.1 && v.norm() <= 1.0 {
                    return v.unit().unwrap();
                }
            }
        }

        /// A rotation, as the frame of two random directions.
        fn rotation(&mut self) -> [[f64; 3]; 3] {
            let f = Frame::new(Point3::ZERO, self.unit(), self.unit()).unwrap();
            [f.x, f.y, f.z].map(|v| v.to_array())
        }
    }

    fn product(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    }

    /// Stretches, shears, mirrors and maps that nearly flatten, fixed and drawn at random as a
    /// rotation, a stretch along the axes with one flipped half the time, and a rotation.
    fn maps(rng: &mut Lcg) -> Vec<Affine> {
        let t = Vec3::new(3.0, -1.5, 2.25);
        let mut out = vec![
            Affine {
                m: [[2.5, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 1.3]],
                t,
            },
            Affine {
                m: [[1.0, 0.8, 0.0], [0.0, 1.0, -0.6], [0.3, 0.0, 1.0]],
                t,
            },
            Affine {
                m: [[-1.2, 0.3, 0.0], [0.0, 0.9, 0.0], [0.2, 0.0, 1.4]],
                t,
            },
            Affine {
                m: [[1.0, 0.0, 0.0], [0.5, 0.03, 0.0], [0.0, 0.0, 1.0]],
                t: Vec3::ZERO,
            },
        ];
        for _ in 0..3 {
            let s = [0, 1, 2].map(|_| 0.05 + 3.0 * rng.next());
            let flip = if rng.next() < 0.5 { -1.0 } else { 1.0 };
            let d = [[flip * s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]];
            let m = product(&product(&rng.rotation(), &d), &rng.rotation());
            let t = rng.unit() * (10.0 * rng.next());
            out.push(Affine { m, t });
        }
        out
    }

    fn sources() -> Vec<Brep> {
        let f = Frame::new(
            Point3::new(0.5, -0.25, 1.0),
            Vec3::new(0.3, 0.2, 0.9),
            Vec3::X,
        )
        .unwrap();
        let block = primitive::block(&f, Vec3::new(2.0, 3.0, 1.5), "b").unwrap();
        let rod = primitive::cylinder(&f, 0.6, 4.0, "c").unwrap();
        vec![
            block.clone(),
            primitive::cylinder(&f, 1.5, 2.0, "c").unwrap(),
            primitive::sphere(&f, 1.25, "s").unwrap(),
            primitive::cone(&f, 1.5, 0.5, 2.0, "k").unwrap(),
            primitive::cone(&f, 1.5, 0.0, 2.0, "k").unwrap(),
            primitive::torus(&f, 2.0, 0.6, "t").unwrap(),
            // Not convex: a block drilled through.
            boolean::difference(&block, &rod).unwrap(),
            // Itself an image, of a ball.
            primitive::ellipsoid(&f, Vec3::new(2.0, 1.0, 0.75), "e").unwrap(),
        ]
    }

    /// `b` with nothing kept about it: its rays are the general path's, its seeds its own mesh.
    fn plain(b: &Brep) -> Brep {
        let mut c = b.clone();
        let _ = c.face_mut(b.face_ids().next().unwrap());
        assert!(c.arena().preimage.get().is_none());
        c
    }

    /// The image's unit normal at the image of `y`, a point of face `f` of `b`: the source's
    /// normal carried by the inverse transposed.
    fn normal_at(b: &Brep, f: FaceId, y: Point3, pre: &Preimage) -> Vec3 {
        let s = &b.face(f).surface;
        let uv = s.project(y);
        let n = s.normal(uv.x, uv.y);
        let k = pre.back;
        Vec3::new(
            k[0][0] * n.x + k[1][0] * n.y + k[2][0] * n.z,
            k[0][1] * n.x + k[1][1] * n.y + k[2][1] * n.z,
            k[0][2] * n.x + k[1][2] * n.y + k[2][2] * n.z,
        )
        .unit()
        .unwrap()
    }

    /// A point of `bb` grown by a fifth each way, at `x` in the unit cube.
    fn within(bb: &Aabb, x: Vec3) -> Point3 {
        let x = x * 1.4 - Vec3::new(0.2, 0.2, 0.2);
        Vec3::new(
            bb.min.x + (bb.max.x - bb.min.x) * x.x,
            bb.min.y + (bb.max.y - bb.min.y) * x.y,
            bb.min.z + (bb.max.z - bb.min.z) * x.z,
        )
    }

    #[test]
    fn a_point_mapped_back_is_placed_as_the_image_places_it() {
        let mut rng = Lcg(0x5eed_a551);
        let (mut far, mut settled, mut near) = (0, 0, 0);
        let (mut made, mut kept) = (0, 0);
        for b in &sources() {
            for a in maps(&mut rng) {
                // Some of the maps that nearly flatten are more than the image's build can do.
                let Ok(image) = affine(b, &a) else {
                    continue;
                };
                made += 1;
                // An image that healing changed keeps no source.
                let Some(pre) = image.arena().preimage.get() else {
                    continue;
                };
                kept += 1;
                let rays = Rays::new(&image).unwrap();
                let mapped = rays.mapped.as_deref().expect("its rays map points back");
                let bare = plain(&image);
                let general = Rays::new(&bare).unwrap();
                assert!(general.mapped.is_none());
                let side = |p: Point3| {
                    let (got, want) = (rays.side(p), general.side(p));
                    assert_eq!(got, want, "{p:?} against {a:?}");
                    got
                };
                // Far from the boundary, drawn through the source's box, grown, then mapped.
                let bb = measure::bbox(&pre.source);
                for _ in 0..200 {
                    let p = pre
                        .forward
                        .point(within(&bb, Vec3::new(rng.next(), rng.next(), rng.next())));
                    far += 1;
                    settled += usize::from(mapped.settles(p).is_some());
                    side(p);
                }
                // Near the boundary: off points of the source's faces along the image's normal,
                // in bands about the image's tolerance.
                let seed = mesh::seed_mesh(&pre.source).unwrap();
                let m = &seed.mesh;
                for (f, range) in &m.faces {
                    for k in range.clone().step_by(1 + range.len() / 4) {
                        let y = m.positions[m.triangles[k][0] as usize];
                        let x = pre.forward.point(y);
                        let n = normal_at(&pre.source, *f, y, pre);
                        for d in [3e-8, 3e-7, 3e-6, 3e-5, 3e-3] {
                            for p in [x + n * d, x - n * d] {
                                // Within the tolerance of the boundary, never settled here.
                                if d == 3e-8 {
                                    assert!(mapped.settles(p).is_none(), "{p:?}");
                                    near += 1;
                                }
                                side(p);
                            }
                        }
                    }
                }
            }
        }
        assert!(kept * 10 >= made * 9, "{kept} of {made}");
        // The far points are nearly all settled by the source.
        assert!(settled * 10 >= far * 9, "{settled} of {far}");
        assert!(near > 0);
    }

    #[test]
    fn an_image_of_an_image_maps_back_to_the_first_solid() {
        let ball = primitive::sphere(&Frame::WORLD, 1.0, "s").unwrap();
        let first = Affine {
            m: [[2.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
            t: Vec3::new(1.0, 0.0, 0.0),
        };
        let second = Affine {
            m: [[0.0, -1.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.3, 1.0]],
            t: Vec3::new(0.0, 2.0, -1.0),
        };
        let once = affine(&ball, &first).unwrap();
        let twice = affine(&once, &second).unwrap();
        let pre = twice.arena().preimage.get().unwrap();
        assert!(matches!(
            pre.source
                .face(pre.source.face_ids().next().unwrap())
                .surface,
            Surface::Sphere(_)
        ));
        let rays = Rays::new(&twice).unwrap();
        let bare = plain(&twice);
        let general = Rays::new(&bare).unwrap();
        let mut rng = Lcg(7);
        for _ in 0..300 {
            let x = Vec3::new(rng.next(), rng.next(), rng.next()) * 2.4 - Vec3::new(1.2, 1.2, 1.2);
            let p = second.point(first.point(x));
            // Inside the ball exactly where the point mapped back is, away from its sphere.
            if (x.norm() - 1.0).abs() > 1e-3 {
                let want = if x.norm() < 1.0 {
                    Side::Inside
                } else {
                    Side::Outside
                };
                assert_eq!(rays.side(p), want, "{x:?}");
                assert!(rays.mapped.as_ref().unwrap().settles(p).is_some());
            }
            assert_eq!(rays.side(p), general.side(p), "{x:?}");
        }
    }

    #[test]
    fn a_changed_image_forgets_its_source() {
        let rod = primitive::cylinder(&Frame::WORLD, 1.0, 2.0, "c").unwrap();
        let a = Affine {
            m: [[1.0, 0.0, 0.6], [0.0, 2.0, 0.0], [0.0, 0.3, 1.0]],
            t: Vec3::ZERO,
        };
        let image = affine(&rod, &a).unwrap();
        assert!(image.arena().preimage.get().is_some());
        let mut moved = image.clone();
        moved.transform(&Transform::translation(Vec3::new(10.0, 0.0, 0.0)));
        assert!(moved.arena().preimage.get().is_none());
        let p = a.point(Point3::new(0.0, 0.0, 1.0));
        assert_eq!(Rays::new(&image).unwrap().side(p), Side::Inside);
        let rays = Rays::new(&moved).unwrap();
        assert!(rays.mapped.is_none());
        assert_eq!(rays.side(p), Side::Outside);
        assert_eq!(rays.side(p + Vec3::new(10.0, 0.0, 0.0)), Side::Inside);
    }

    #[test]
    fn a_map_too_near_flat_to_certify_keeps_no_source() {
        let block = primitive::block(&Frame::WORLD, Vec3::new(1.0, 1.0, 1.0), "b").unwrap();
        // Invertible, but its computed inverse is too far off for a bound.
        let a = Affine {
            m: [[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-15, 0.0], [0.0, 0.0, 1.0]],
            t: Vec3::ZERO,
        };
        assert!(Preimage::of(&block, &a).is_none());
        // A map that keeps its shape well certifies, its bound below its least stretch.
        let a = Affine {
            m: [[2.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]],
            t: Vec3::ZERO,
        };
        let pre = Preimage::of(&block, &a).unwrap();
        assert!(pre.shrink <= 0.5 && pre.shrink > 0.4);
        assert!(pre.norm >= (4.0f64 + 0.25 + 1.0).sqrt());
    }

    /// Points to place against the image `pre` keeps the source of: `count` drawn through the
    /// source's box, grown, then mapped; and points off the source's faces along the image's
    /// normal by each of `steps`, both ways.
    fn probes(pre: &Preimage, rng: &mut Lcg, count: usize, steps: &[f64]) -> Vec<Point3> {
        let bb = measure::bbox(&pre.source);
        let mut out: Vec<Point3> = (0..count)
            .map(|_| {
                pre.forward
                    .point(within(&bb, Vec3::new(rng.next(), rng.next(), rng.next())))
            })
            .collect();
        let seed = mesh::seed_mesh(&pre.source).unwrap();
        let m = &seed.mesh;
        for (f, range) in &m.faces {
            for k in range.clone().step_by(1 + range.len() / 4) {
                let y = m.positions[m.triangles[k][0] as usize];
                let x = pre.forward.point(y);
                let n = normal_at(&pre.source, *f, y, pre);
                for &d in steps {
                    out.extend([x + n * d, x - n * d]);
                }
            }
        }
        out
    }

    /// The images of [`sources`] by [`maps`] that keep their source.
    fn images(rng: &mut Lcg) -> Vec<Brep> {
        let mut out = Vec::new();
        for b in &sources() {
            for a in maps(rng) {
                if let Ok(image) = affine(b, &a)
                    && image.arena().preimage.get().is_some()
                {
                    out.push(image);
                }
            }
        }
        out
    }

    #[test]
    fn an_image_builds_its_seeds_only_for_what_its_source_does_not_settle() {
        let mut rng = Lcg(0x1a2e_5eed);
        let (mut images_seen, mut built_by_a_point) = (0, 0);
        for image in images(&mut rng) {
            images_seen += 1;
            let pre = image.arena().preimage.get().unwrap();
            let points = probes(pre, &mut rng, 200, &[3e-8, 3e-7, 3e-6, 3e-5, 3e-3]);
            let lazy = Rays::new(&image).unwrap();
            assert!(lazy.puts_off_seeds());
            assert!(lazy.seeds.get().is_none() && image.arena().rays.get().is_none());
            let mapped = lazy.mapped.as_deref().unwrap();
            // Points the source settles build nothing.
            for &p in &points {
                if mapped.settles(p).is_some() {
                    lazy.side(p);
                }
            }
            assert!(lazy.seeds.get().is_none() && image.arena().rays.get().is_none());
            // Rays as `new` makes them for any other arena: the seeds built at once.
            let at_once = Rays::new(&image).unwrap();
            at_once.build_seeds().unwrap();
            // The widest tolerance `new` gave the source's rays without the seeds is theirs.
            assert_eq!(widest(&image).to_bits(), at_once.seeds().widest.to_bits());
            // Rays that put their seeds off and first need them for a point, for a parity or
            // for a ray, then answer every point and ray as those built at once do.
            let by_point = Rays::new(&image).unwrap();
            let by_parity = Rays::new(&image).unwrap();
            let by_ray = Rays::new(&image).unwrap();
            let middle = {
                let bb = measure::bbox(&image);
                (bb.min + bb.max) * 0.5
            };
            for (k, &p) in points.iter().enumerate() {
                let want = at_once.holds(p);
                assert_eq!(lazy.holds(p), want, "{p:?}");
                assert_eq!(by_point.holds(p), want, "{p:?}");
                assert_eq!(by_point.side(p), at_once.side(p), "{p:?}");
                assert_eq!(by_parity.parity(p), at_once.parity(p), "{p:?}");
                if k % 16 == 0 {
                    let d = middle - p + rng.unit();
                    assert_eq!(
                        by_ray.cast(p, d, (0.0, 1e3)),
                        at_once.cast(p, d, (0.0, 1e3))
                    );
                }
            }
            built_by_a_point += usize::from(lazy.seeds.get().is_some());
            // All share the arena's seeds.
            for rays in [&lazy, &by_point, &by_parity, &by_ray] {
                if let Some(seeds) = rays.seeds.get() {
                    assert!(Arc::ptr_eq(seeds, at_once.seeds.get().unwrap()));
                }
            }
        }
        assert!(images_seen >= 30, "{images_seen}");
        // The points within the tolerance of the boundary need the image's own seeds.
        assert_eq!(built_by_a_point, images_seen);
    }

    #[test]
    fn an_image_that_cannot_be_meshed_is_searched_by_its_faces_boxes() {
        let mut rng = Lcg(0xb0_c5e5);
        let mut cast = 0;
        for image in images(&mut rng).into_iter().step_by(3) {
            let pre = image.arena().preimage.get().unwrap();
            // The same image, whose seed mesh fails.
            let failing = affine(&pre.source, &pre.forward).unwrap();
            assert!(failing.arena().preimage.get().is_some());
            let no_mesh = Err(Error::Numerical("no mesh".into()));
            assert!(failing.arena().rays.set(no_mesh).is_ok());
            let boxed = Rays::new(&failing).unwrap();
            let meshed = Rays::new(&image).unwrap();
            for p in probes(pre, &mut rng, 100, &[3e-8, 3e-6, 3e-5, 3e-3]) {
                assert_eq!(boxed.side(p), meshed.side(p), "{p:?}");
                assert_eq!(boxed.parity(p), meshed.parity(p), "{p:?}");
            }
            assert!(
                boxed
                    .seeds()
                    .cells
                    .iter()
                    .all(|(_, c)| matches!(c, Cell::Box(_)))
            );
            // Rays through the middle cross where those seeded by the mesh do.
            let bb = measure::bbox(&image);
            let middle = (bb.min + bb.max) * 0.5;
            let size = bb.diagonal();
            for _ in 0..20 {
                let o = middle + rng.unit() * size;
                let d = middle - o + rng.unit() * (0.2 * size);
                let ts = |h: Vec<Hit>| h.iter().map(|h| h.t).collect::<Vec<f64>>();
                let x = ts(boxed.cast(o, d, (0.0, 3.0 * size)).unwrap());
                let y = ts(meshed.cast(o, d, (0.0, 3.0 * size)).unwrap());
                assert_eq!(x.len(), y.len(), "from {o:?}: {x:?} {y:?}");
                assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() <= 1e-9 * size));
                cast += x.len();
            }
            // Rays that do not put their seeds off still fail for want of them.
            let bare = plain(&failing);
            let no_mesh = Err(Error::Numerical("no mesh".into()));
            assert!(bare.arena().rays.set(no_mesh).is_ok());
            assert!(Rays::new(&bare).is_err());
        }
        assert!(cast > 0);
    }

    #[test]
    fn an_image_whose_source_has_no_rays_builds_its_seeds_at_once() {
        let ball = primitive::sphere(&Frame::WORLD, 1.0, "s").unwrap();
        let a = Affine {
            m: [[2.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
            t: Vec3::new(1.0, 0.0, 0.0),
        };
        let image = affine(&ball, &a).unwrap();
        let pre = image.arena().preimage.get().unwrap();
        let no_seeds = Err(Error::Numerical("no seeds".into()));
        assert!(pre.source.arena().rays.set(no_seeds).is_ok());
        let rays = Rays::new(&image).unwrap();
        assert!(rays.mapped.is_none() && !rays.puts_off_seeds());
        assert!(rays.seeds.get().is_some());
        assert_eq!(rays.side(a.point(Point3::ZERO)), Side::Inside);
        // And fails with them, as before.
        let failing = affine(&ball, &a).unwrap();
        let no_mesh = Err(Error::Numerical("no mesh".into()));
        assert!(failing.arena().rays.set(no_mesh).is_ok());
        assert!(Rays::new(&failing).is_err());
    }

    #[test]
    fn an_arenas_rays_share_its_faces_domains_and_another_arenas_take_none() {
        let ball = primitive::sphere(&Frame::WORLD, 1.0, "s").unwrap();
        let a = Affine {
            m: [[2.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
            t: Vec3::new(1.0, 0.0, 0.0),
        };
        let image = affine(&ball, &a).unwrap();
        // A point on the boundary, which only the image's own seeds place.
        let on = a.point(Vec3::new(0.6, 0.0, 0.8));
        let first = Rays::new(&image).unwrap();
        let f = image.face_ids().next().unwrap();
        let early: *const _ = first.domain(f);
        assert!(first.seeds.get().is_none());
        assert_eq!(first.side(on), Side::On);
        assert!(first.seeds.get().is_some());
        assert!(std::ptr::eq(first.domain(f), early));
        // Rays made later, of the arena or of a copy, on this thread or another, take the
        // domains the arena keeps.
        let second = Rays::new(&image).unwrap();
        assert_eq!(second.side(on), Side::On);
        assert!(Arc::ptr_eq(
            second.seeds.get().unwrap(),
            first.seeds.get().unwrap()
        ));
        assert!(std::ptr::eq(second.domain(f), early));
        let copy = image.clone();
        assert!(std::ptr::eq(Rays::new(&copy).unwrap().domain(f), early));
        // A WebAssembly host may run no other thread.
        if !cfg!(target_family = "wasm") {
            let elsewhere = std::thread::scope(|s| {
                s.spawn(|| Rays::new(&copy).unwrap().domain(f) as *const _ as usize)
                    .join()
                    .unwrap()
            });
            assert_eq!(elsewhere, early as usize);
        }
        for f in image.face_ids() {
            assert!(second.domain(f).surface == image.face(f).surface);
        }
        // Another arena of as many faces takes none of them.
        let other = affine(&ball, &Affine { t: Vec3::ZERO, ..a }).unwrap();
        assert_eq!(other.face_count(), image.face_count());
        let third = Rays::new(&other).unwrap();
        assert_eq!(third.side(a.vector(Vec3::new(0.6, 0.0, 0.8))), Side::On);
        assert!(!std::ptr::eq(third.domain(f), early));
        for f in other.face_ids() {
            assert!(third.domain(f).surface == other.face(f).surface);
        }
        // A changed copy drops them with the rest of the arena's memo.
        let mut moved = image.clone();
        moved.transform(&Transform::translation(Vec3::X));
        assert!(!std::ptr::eq(Rays::new(&moved).unwrap().domain(f), early));
    }

    #[test]
    fn a_solid_and_its_memo_keep_their_auto_traits() {
        fn all<T: Send + Sync + std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        all::<Brep>();
        all::<Preimage>();
    }

    #[test]
    fn a_line_through_a_stretched_cones_tip_crosses_its_side_twice() {
        // The pointed cone of radius 1.5 and height 2, stretched 2.5, 0.4 and 1.3 along the axes:
        // its side is a spline. A line passing within about a millionth of its apex crosses the
        // side twice there, half a micrometre apart, in and out. The patches round the apex all
        // shrink to the tolerance's size near such a line, but they lie at one place along it, and
        // both crossings are found. Each is the root of the cone's quadric along the line, mapped
        // back: `|w|² = (1 + tan² α)(w·a)²` with `w` the point less the apex, `a` the axis.
        let f = Frame::new(
            Point3::new(0.5, -0.25, 1.0),
            Vec3::new(0.3, 0.2, 0.9),
            Vec3::X,
        )
        .unwrap();
        let cone = primitive::cone(&f, 1.5, 0.0, 2.0, "k").unwrap();
        let scale = Vec3::new(2.5, 0.4, 1.3);
        let shift = Vec3::new(3.0, -1.5, 2.25);
        let a = Affine {
            m: [
                [scale.x, 0.0, 0.0],
                [0.0, scale.y, 0.0],
                [0.0, 0.0, scale.z],
            ],
            t: shift,
        };
        let image = affine(&cone, &a).unwrap();
        let side = image
            .face_ids()
            .find(|&f| matches!(image.face(f).surface, Surface::Nurbs(_)))
            .expect("the stretched side is a spline");
        let o = Point3::new(5.797129515761882, -1.4349736897437264, 5.96352420819847);
        let d = Vec3::new(0.5773052102030333, 0.6129055314973827, 0.5395048690534149);
        let line = crate::geom::Curve::Line(crate::geom::Line { origin: o, dir: d });
        let hits =
            crate::boolean::csi::curve_surface(&line, (0.0, 1e-3), &image.face(side).surface);
        // The line back in the cone's own space, and the quadric's roots along it.
        let back = |v: Vec3| Vec3::new(v.x / scale.x, v.y / scale.y, v.z / scale.z);
        let (w0, e) = (back(o - shift) - (f.origin + f.z * 2.0), back(d));
        let k = 1.0 + (1.5f64 / 2.0).powi(2);
        let qa = e.dot(e) - k * e.dot(f.z).powi(2);
        let qb = 2.0 * (w0.dot(e) - k * w0.dot(f.z) * e.dot(f.z));
        let qc = w0.dot(w0) - k * w0.dot(f.z).powi(2);
        let root = (qb * qb - 4.0 * qa * qc).sqrt();
        let want = [(-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)];
        let (lo, hi) = (want[0].min(want[1]), want[0].max(want[1]));
        assert!(hi - lo > 4.0 * crate::tol::LINEAR, "{lo} and {hi}");
        assert_eq!(hits.ts.len(), 2, "{:?} against {lo} and {hi}", hits.ts);
        for (got, want) in hits.ts.iter().zip([lo, hi]) {
            assert!(
                (got - want).abs() <= 1e-3 * crate::tol::LINEAR,
                "{got} against {want}"
            );
        }
    }

    #[test]
    fn a_line_from_just_inside_a_stretched_balls_pole_leaves_it_past_the_pole() {
        // The ball of radius 1.25, sheared by an affine map: its one face is a spline with a pole
        // at each end of its axis. A line from 3·10⁻⁸ inside the ball beside the image of a pole,
        // heading out through the pole's neighborhood, leaves once, 4.4·10⁻⁸ along. The patches
        // round the pole run into one stretch, whose crossing is sought by the height over the
        // surface; at the pole that height has the normal's limit there, and is not the distance,
        // which would cross zero at the pole and nowhere past it. The crossing is the root of the
        // ball's equation along the line, mapped back.
        let f = Frame::new(
            Point3::new(0.5, -0.25, 1.0),
            Vec3::new(0.3, 0.2, 0.9),
            Vec3::X,
        )
        .unwrap();
        let ball = primitive::sphere(&f, 1.25, "s").unwrap();
        let m = [[1.0, 0.8, 0.0], [0.0, 1.0, -0.6], [0.3, 0.0, 1.0]];
        let shift = Vec3::new(3.0, -1.5, 2.25);
        let image = affine(&ball, &Affine { m, t: shift }).unwrap();
        let side = image.face_ids().next().unwrap();
        assert!(matches!(image.face(side).surface, Surface::Nurbs(_)));
        let o = Point3::new(3.8930672168002554, -2.788354035569163, 4.676383762833677);
        let d = Vec3::new(
            -0.26720409760625546,
            -0.5345081967460461,
            0.8018122958858369,
        );
        let line = crate::geom::Curve::Line(crate::geom::Line { origin: o, dir: d });
        let hits =
            crate::boolean::csi::curve_surface(&line, (-1e-3, 1e-3), &image.face(side).surface);
        // The line back in the ball's own space, by the inverse of `m`, and the ball's equation.
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let cof = |i: usize, j: usize| {
            let (r, c) = ([(i + 1) % 3, (i + 2) % 3], [(j + 1) % 3, (j + 2) % 3]);
            m[r[0]][c[0]] * m[r[1]][c[1]] - m[r[0]][c[1]] * m[r[1]][c[0]]
        };
        let back = |v: Vec3| {
            let row = |i: usize| (cof(0, i) * v.x + cof(1, i) * v.y + cof(2, i) * v.z) / det;
            Vec3::new(row(0), row(1), row(2))
        };
        let (w, e) = (back(o - shift) - f.origin, back(d));
        let (qa, qb, qc) = (e.dot(e), 2.0 * w.dot(e), w.dot(w) - 1.25 * 1.25);
        assert!(qc < 0.0, "the line starts inside the ball");
        let want = (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa);
        assert!(want > 0.0 && want < 1e-7, "{want}");
        assert_eq!(hits.ts.len(), 1, "{:?} against {want}", hits.ts);
        assert!(
            (hits.ts[0] - want).abs() <= 1e-3 * crate::tol::LINEAR,
            "{:?} against {want}",
            hits.ts
        );
    }
}
