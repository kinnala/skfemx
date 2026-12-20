//! Where a ray crosses a solid's faces, from the exact geometry.
//!
//! [`Rays`] meshes the arena once. A ray's candidate faces are those with a mesh triangle within
//! twice the mesh deflection of it: a face's exact surface lies within the deflection of its mesh,
//! so no crossing is missed. On each, over the stretches of the ray that pass those triangles, the
//! line is intersected with the face's surface exactly, in closed form on a plane, cylinder, cone,
//! sphere and torus. An arena whose faces all lie on those five is not meshed: a face's box stands
//! for its triangles, and the face is searched over the whole stretch of the ray through it. A
//! crossing counts where it lies inside the face and its `t` in the ray's range. One crossing on an
//! edge between two faces counts once, as does a ray that touches a surface without crossing it.
//!
//! Whether a solid holds a point is the parity of a ray's crossings, except where the point lies
//! on a face within the tolerance, which is on the boundary, and in a solid proved convex (see
//! [`convex`]), where its faces' surfaces decide. An affine image of a solid answers for a point
//! clear of its boundary by mapping it back to that solid (see [`mapped`]).

use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use crate::{
    boolean::{
        classify::DIRECTIONS,
        csi::curve_surface,
        domain::{Domain, Frozen, Where},
        face_domain,
    },
    error::{Error, Result},
    geom::{Curve, Line, Surface},
    math::{Aabb, Point3, Vec3},
    mesh::{
        self,
        bvh::{Bvh, box_gap, on_triangle, segment_triangle},
    },
    tol,
    topo::{Brep, FaceId},
};

mod convex;
mod mapped;

pub(crate) use convex::{Region, Ring};
pub(crate) use mapped::Preimage;

/// The regions of the faces of a convex solid, where the arena is one proved convex (see
/// [`convex`]), its faces' domains worked out here for the proof alone; `None` otherwise.
pub(crate) fn convex_regions(b: &Brep) -> Option<Vec<Region>> {
    let domains: Vec<OnceCell<Domain>> = b.face_ids().map(|_| OnceCell::new()).collect();
    convex::regions(b, |f| domains[f.index()].get_or_init(|| face_domain(b, f)))
}

/// The solid torus the arena is, where it is one (see [`convex::ring`]).
pub(crate) fn ring(b: &Brep) -> Option<Ring> {
    convex::ring(b)
}

/// Where a ray crosses a face: `t` along its unit direction, the point, the face and the face's
/// outward normal there. `on_edge` where the point lies on the face's boundary: the ray passes
/// through an edge there, and the face next to it has a crossing at the same point.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Hit {
    pub t: f64,
    pub point: Point3,
    pub face: FaceId,
    pub normal: Vec3,
    pub on_edge: bool,
}

/// How far past the ends of its range a crossing may lie and still count, and how near the
/// surface a ray stays over a stretch it only grazes.
const ON: f64 = 0.01 * tol::LINEAR;

/// Where a point lies against an arena's solids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Inside,
    /// On the boundary, within the linear tolerance.
    On,
    Outside,
}

/// An arena prepared for casting rays at its faces: its mesh, a box tree over it, and each face's
/// trimmed domain on its surface.
pub struct Rays<'a> {
    b: &'a Brep,
    /// The arena's seeds, set by [`Rays::new`], but for an image that puts them off (see
    /// [`Rays::puts_off_seeds`]), which builds them when a point or a ray first needs them.
    seeds: OnceCell<Arc<Seeds>>,
    /// For a convex solid, the region each face's surface bounds: the solid is where every one
    /// holds the point. `None` for any other arena. Set with the seeds, which keep the proof.
    convex: OnceCell<Option<Arc<Convex>>>,
    /// Where the arena is an affine image of another solid (see [`mapped`]), that solid's rays,
    /// which settle a point mapped back to it wherever that answers as the arena's would.
    mapped: Option<Box<mapped::Mapped<'a>>>,
    /// Rays stay on the thread that made them, as they did while they held their faces' domains
    /// themselves: the domains are now the arena's, which cross threads, and this keeps the
    /// type's auto traits as they were.
    _local: PhantomData<Rc<()>>,
}

// The seeds, the domains and the convex proof are cells filled once: one whose making panics is
// left empty, and the next ask makes it afresh, so nothing a panic interrupts is seen half made.
// `Rays` stays as unwind safe as it was when it held them outright.
impl std::panic::UnwindSafe for Rays<'_> {}

/// A convex solid's faces' regions (see [`convex`]), and what they settle.
///
/// Let `outside(p)` be the greatest signed distance of `p` outside a region. The proof puts every
/// face and edge within [`tol::LINEAR`] of every region, so the solid, which lies in the convex
/// hull of its boundary, lies where `outside` is at most that. A point where `outside` exceeds
/// [`CLEAR`] is then more than twice the tolerance from every face and edge, so no face holds it
/// within the tolerance, and every ray from it that decides, decides it is outside: rays alone
/// give that answer or none.
///
/// Each face lies on its own region's surface, and each edge within the tolerance of its faces'
/// surfaces, so the boundary lies where `outside` is at least minus the tolerance. The set where
/// `outside` is below minus [`CLEAR`] is convex, so connected, and a point of it is more than
/// twice the tolerance from every face and edge: it meets no point of the boundary, and lies
/// wholly in the solid or wholly out of it. The first point of it that rays decide says which
/// for all of it, and any ray from a point of it that decides agrees. Between the two, rays and
/// the faces decide as for any solid.
#[derive(Debug)]
pub(crate) struct Convex {
    regions: Vec<Region>,
    /// Whether the solid holds the points deeper than [`CLEAR`] inside every region, once rays
    /// have said.
    deep: OnceLock<bool>,
}

/// How far outside every region, or inside, a convex solid's regions settle a point: three times
/// the tolerance, which leaves a point that far more than the tolerance from the boundary even
/// where an edge strays the tolerance from its faces' surfaces.
const CLEAR: f64 = 3.0 * tol::LINEAR;

impl Convex {
    fn outside(&self, p: Point3) -> f64 {
        self.regions
            .iter()
            .map(|r| r.outside(p))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Where a ray's search starts: for each face, the cells it lies in or near, which a box tree
/// holds. A cell is a triangle of the arena's seed mesh, which the face lies within the mesh's
/// deflection of; or, where every face's surface meets a line in closed form, so that a face is
/// searched along the whole stretch of a ray through its box at no more cost, the face's box.
/// Boxes also stand in for the mesh of an image that put off its seeds and then cannot be meshed
/// (see [`Rays::puts_off_seeds`]).
#[derive(Debug)]
pub(crate) struct Seeds {
    /// Each cell and its face, at the index the tree names it by.
    cells: Vec<(FaceId, Cell)>,
    tree: Bvh,
    /// How far a face may lie from its cells: the mesh's deflection, or none for boxes.
    deflection: f64,
    /// How far from its cells a ray may meet a face: twice the mesh's deflection, or twice the
    /// widest tolerance for boxes.
    pad: f64,
    /// The widest tolerance of any edge or vertex: the linear one but on imported geometry.
    widest: f64,
    /// The cells' box: the arena lies within the deflection of it.
    reach: Aabb,
    /// The regions of a convex solid's faces, proved once for the arena.
    convex: OnceLock<Option<Arc<Convex>>>,
}

/// A place a face lies in or near.
#[derive(Clone, Copy, Debug)]
enum Cell {
    /// A triangle of the face's mesh.
    Tri([Point3; 3]),
    /// The face's box.
    Box(Aabb),
}

/// The widest tolerance of any edge or vertex of `b`: the linear one but on imported geometry.
fn widest(b: &Brep) -> f64 {
    let (vertices, edges) = b.tolerant();
    vertices
        .iter()
        .map(|v| v.1)
        .chain(edges.iter().map(|e| e.1))
        .fold(tol::LINEAR, f64::max)
}

impl Seeds {
    fn new(b: &Brep) -> Result<Arc<Seeds>> {
        let widest = widest(b);
        if boxable(b, false) {
            return Ok(Seeds::boxed(face_boxes(b), widest));
        }
        Seeds::meshed(b, widest)
    }

    /// The seeds whose cells are the faces' boxes.
    fn boxed(boxes: Vec<(FaceId, Aabb)>, widest: f64) -> Arc<Seeds> {
        let mut reach = Aabb::EMPTY;
        boxes.iter().for_each(|(_, bb)| reach.union(bb));
        Arc::new(Seeds {
            tree: Bvh::of_boxes(boxes.iter().map(|(_, bb)| *bb).collect()),
            cells: boxes
                .into_iter()
                .map(|(f, bb)| (f, Cell::Box(bb)))
                .collect(),
            deflection: 0.0,
            pad: 2.0 * widest,
            widest,
            reach,
            convex: OnceLock::new(),
        })
    }

    /// The seeds from the arena's seed mesh, its triangles the cells.
    fn meshed(b: &Brep, widest: f64) -> Result<Arc<Seeds>> {
        let seed = mesh::seed_mesh(b)?;
        let m = &seed.mesh;
        let tree = Bvh::new(m);
        let mut face_of = vec![None; m.triangles.len()];
        for (f, range) in &m.faces {
            for k in range.clone() {
                face_of[k] = Some(*f);
            }
        }
        let cells = m
            .triangles
            .iter()
            .zip(face_of)
            // The tree names triangles by index, so each keeps its place.
            .map(|(t, f)| {
                let f = f.expect("every mesh triangle lies in its face's range");
                (f, Cell::Tri(t.map(|i| m.positions[i as usize])))
            })
            .collect();
        let mut reach = Aabb::EMPTY;
        for &q in &m.positions {
            reach.add(q);
        }
        Ok(Arc::new(Seeds {
            cells,
            tree,
            deflection: seed.options.linear,
            pad: 2.0 * seed.options.linear,
            widest,
            reach,
            convex: OnceLock::new(),
        }))
    }
}

/// Whether [`face_boxes`] bounds every face of `b`: where every face lies on a plane, cylinder,
/// cone, sphere or torus, whose meeting with a line has a closed form, and no edge is a rational
/// spline; or, with `splines`, also where faces lie on spline surfaces and edges are rational
/// splines, which lie in the hulls of their control points as well.
///
/// Without `splines`, these are the arenas whose seeds are boxes: a face is searched along the
/// whole stretch of a ray through its box at no more cost than through a triangle. A spline face
/// is searched along such a stretch by the same exact intersection as along a triangle's,
/// [`curve_surface`], which cuts the surface into Bézier patches, drops each whose control points
/// the line clears or whose stretch of the line lies beyond the range, and solves or halves the
/// rest, within the same bound on its work: a longer stretch finds every crossing a shorter one
/// does, at more cost. So an image falls back to boxes only where it cannot be meshed.
fn boxable(b: &Brep, splines: bool) -> bool {
    b.face_ids().all(|f| {
        let face = b.face(f);
        let surface = match &face.surface {
            Surface::Plane(_) | Surface::Cylinder(_) | Surface::Sphere(_) | Surface::Torus(_) => {
                true
            }
            Surface::Cone(c) => c.half_angle.cos().abs() > 1e-9,
            Surface::Nurbs(_) => splines,
            _ => false,
        };
        surface
            && (splines
                || face.loops.iter().all(|&lp| {
                    b.lp(lp).coedges.iter().all(|&co| {
                        let edge = b.edge(b.coedge(co).edge);
                        !matches!(edge.curve, Some(Curve::Nurbs(_)))
                    })
                }))
    })
}

/// Each face's box, for an arena [`boxable`] bounds. The box holds the face's edges, at their ends
/// and coordinate extremes or, for a spline or a rational spline, its control points, and for a
/// sphere, a torus or a spline surface the whole surface: a plane face lies in the convex hull of
/// its edges, a cylinder or cone face is ruled by lines along which each coordinate peaks at the
/// face's boundary, and a spline surface or curve lies in the convex hull of its control points,
/// its weights being positive (Piegl and Tiller, *The NURBS Book*, 2nd ed., 1997, §4.2, §4.4).
fn face_boxes(b: &Brep) -> Vec<(FaceId, Aabb)> {
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    b.face_ids()
        .map(|f| {
            let face = b.face(f);
            let mut bb = Aabb::EMPTY;
            match &face.surface {
                Surface::Nurbs(ns) => ns.control_points().iter().for_each(|&q| bb.add(q)),
                Surface::Sphere(s) => {
                    let r = Vec3::new(s.radius, s.radius, s.radius);
                    bb.add(s.frame.origin - r);
                    bb.add(s.frame.origin + r);
                }
                Surface::Torus(t) => {
                    // Across its axis as far as the outer equator, along it the tube's radius.
                    let z = t.frame.z;
                    let k = [z.x, z.y, z.z].map(|a| {
                        (t.major + t.minor) * (1.0 - a * a).max(0.0).sqrt() + t.minor * a.abs()
                    });
                    let r = Vec3::new(k[0], k[1], k[2]);
                    bb.add(t.frame.origin - r);
                    bb.add(t.frame.origin + r);
                }
                // A plane, cylinder or cone face: its edges bound it.
                _ => {}
            }
            for &lp in &face.loops {
                for &co in &b.lp(lp).coedges {
                    let edge = b.edge(b.coedge(co).edge);
                    bb.add(b.vertex(edge.start).point);
                    bb.add(b.vertex(edge.end).point);
                    let Some(c) = &edge.curve else { continue };
                    // A spline lies in the convex hull of its control points.
                    if let Curve::Nurbs(n) = c {
                        n.control_points().iter().for_each(|&q| bb.add(q));
                        continue;
                    }
                    if let Some(s) = c.spline() {
                        s.control_points().iter().for_each(|&q| bb.add(q));
                        continue;
                    }
                    let (t0, t1) = edge.range;
                    bb.add(c.eval(t0));
                    bb.add(c.eval(t1));
                    for ax in axes {
                        for t in c.extremes(ax, t0, t1) {
                            bb.add(c.eval(t));
                        }
                    }
                }
            }
            (f, bb)
        })
        .collect()
}

impl<'a> Rays<'a> {
    /// The arena prepared for rays: the cells a ray's search starts from, its faces' boxes or the
    /// triangles of its seed mesh, built once for the arena and shared by all its rays.
    ///
    /// Fails where the arena's seed mesh, which seeds rays unless every face lies on a plane,
    /// cylinder, cone, sphere or torus, cannot be built. An affine image that keeps the solid it
    /// was mapped from, where that solid's own rays can be prepared, does not build its seeds
    /// here: they are built when a point the source does not settle, or a ray, first needs them,
    /// and where the image's mesh then cannot be built its faces' boxes stand in for it. So
    /// `new` does not fail for such an image for want of a mesh, and no method fails later for
    /// it either.
    pub fn new(b: &'a Brep) -> Result<Rays<'a>> {
        let mapped = b
            .arena()
            .preimage
            .get()
            .and_then(|pre| mapped::Mapped::new(pre, widest(b)))
            .map(Box::new);
        let rays = Rays {
            b,
            seeds: OnceCell::new(),
            convex: OnceCell::new(),
            mapped,
            _local: PhantomData,
        };
        if !rays.puts_off_seeds() {
            rays.build_seeds()?;
        }
        Ok(rays)
    }

    /// Builds the arena's seeds now, with the convex proof they keep, as [`Rays::new`] does for
    /// rays that do not put them off; the arena's error where its seeds cannot be built.
    fn build_seeds(&self) -> Result<()> {
        let seeds = self
            .b
            .arena()
            .rays
            .get_or_init(|| Seeds::new(self.b))
            .clone()?;
        let _ = self.seeds.set(seeds);
        self.convex();
        Ok(())
    }

    /// Whether these rays put off building the arena's seeds until a point or a ray needs them:
    /// where the arena is an affine image whose source settles points (see [`mapped`]), and its
    /// faces' boxes can stand in for its mesh should that fail, which the planes and spline
    /// surfaces an image's faces lie on always can ([`boxable`]). A point the source settles
    /// then needs no mesh of the image, and every other answer is the one the seeds give as if
    /// built at once: they are the same seeds, the arena's, built by the same call.
    fn puts_off_seeds(&self) -> bool {
        self.mapped.is_some() && boxable(self.b, true)
    }

    /// The arena's seeds, built now if put off: those every ray of the arena shares, or, where an
    /// image that put them off cannot be meshed, its faces' boxes, which hold its faces (see
    /// [`face_boxes`]).
    fn seeds(&self) -> &Seeds {
        self.seeds.get_or_init(|| {
            match self.b.arena().rays.get_or_init(|| Seeds::new(self.b)) {
                Ok(seeds) => seeds.clone(),
                // Only rays that put their seeds off come here, `new` having failed for any
                // other, and those [`boxable`] has bounded.
                Err(_) => Seeds::boxed(face_boxes(self.b), widest(self.b)),
            }
        })
    }

    /// Each face's trimmed domain, made when a ray or a point first asks about the face and kept
    /// in the arena's memo, which every copy of the arena shares, on any thread, until the arena
    /// changes and drops it: a face's domain is a function of the arena alone.
    fn domains(&self) -> &'a [OnceLock<Frozen>] {
        let b = self.b;
        b.arena()
            .domains
            .get_or_init(|| b.face_ids().map(|_| OnceLock::new()).collect())
    }

    /// The regions of a convex solid's faces, proved once for the arena's seeds.
    fn convex(&self) -> Option<&Convex> {
        self.convex
            .get_or_init(|| {
                self.seeds()
                    .convex
                    .get_or_init(|| self.convex_regions())
                    .clone()
            })
            .as_deref()
    }

    /// Face `f`'s trimmed domain.
    pub(crate) fn domain(&self, f: FaceId) -> &'a Frozen {
        self.domains()[f.index()].get_or_init(|| face_domain(self.b, f).frozen())
    }

    /// The regions of the solid's faces, where it is proved convex.
    fn convex_regions(&self) -> Option<Arc<Convex>> {
        let regions = convex::regions(self.b, |f| self.domain(f))?;
        Some(Arc::new(Convex {
            regions,
            deep: OnceLock::new(),
        }))
    }

    /// Whether the convex solid holds the points deeper than [`CLEAR`] inside its faces' regions,
    /// `p` being one of them: rays decide it once, from the first such point they decide. `None`
    /// until then.
    fn deep_inside(&self, convex: &Convex, p: Point3) -> Option<bool> {
        if let Some(&held) = convex.deep.get() {
            return Some(held);
        }
        let held = self.by_rays(p)?;
        Some(*convex.deep.get_or_init(|| held))
    }

    /// Whether a solid of the arena holds `p`, by the parity of a ray's crossings of its faces: a
    /// point in a void, or between solids, is held by none. A point within the tolerance of a
    /// face is on its boundary, and so is one from which no ray says: a ray that passes through
    /// an edge, grazes a face or starts on one does not say, and the next direction is tried.
    /// `None` on the boundary.
    ///
    /// A convex solid answers from its faces' regions, away from its boundary, as rays would (see
    /// [`Convex`]). An affine image that put off its seeds builds them for the first point its
    /// source does not settle (see [`Rays::new`]).
    pub fn holds(&self, p: Point3) -> Option<bool> {
        self.decide(p, true)
    }

    /// Whether the arena's solids hold `p`, by the parity of rays alone where the regions of a
    /// convex solid do not settle it: [`Rays::holds`], without its answer for a point within the
    /// tolerance of a face, which rays decide where they can, as the booleans' classifier does.
    pub(crate) fn parity(&self, p: Point3) -> Option<bool> {
        self.decide(p, false)
    }

    fn decide(&self, p: Point3, faces_hold: bool) -> Option<bool> {
        // A point the solid this arena is an image of settles, as the rest would (see [`mapped`]).
        if let Some(held) = self.mapped.as_ref().and_then(|m| m.settles(p)) {
            return Some(held);
        }
        let seeds = self.seeds();
        if seeds.cells.is_empty() {
            return Some(false);
        }
        let reach = &seeds.reach;
        // The arena lies within the deflection of its cells' box.
        let pad = seeds.deflection + seeds.widest;
        if (0..3).any(|k| p[k] < reach.min[k] - pad || p[k] > reach.max[k] + pad) {
            return Some(false);
        }
        if let Some(convex) = self.convex() {
            let out = convex.outside(p);
            if out > CLEAR {
                return Some(false);
            }
            if out < -CLEAR {
                // Rays decide the deep set's side from `p` itself, or have from another point.
                if let Some(held) = self.deep_inside(convex, p) {
                    return Some(held);
                }
            }
        }
        self.cast_from(p, faces_hold)
    }

    /// Whether `p` lies on a face, within the tolerance: on its surface and inside its loops, or
    /// on its boundary, by the face's exact domain. Every ray from such a point starts on the
    /// face, and none would say. A face lies within the deflection of its cells, so only a face
    /// with a cell that near `p`, and the tolerance more, can hold it; `near` holds every such
    /// cell, among others.
    fn on_a_face(&self, p: Point3, near: &[usize]) -> bool {
        let pad = self.on_face_reach();
        let seeds = self.seeds();
        let boxes = seeds.tree.boxes();
        let point = Aabb { min: p, max: p };
        // Each face once, at its first cell that near, until one holds the point.
        let mut asked: Vec<FaceId> = Vec::new();
        for &k in near {
            let (f, cell) = &seeds.cells[k];
            if asked.contains(f) || box_gap(&boxes[k], &point) > pad {
                continue;
            }
            if let Cell::Tri(tri) = cell
                && p.dist(on_triangle(p, tri)) > pad
            {
                continue;
            }
            asked.push(*f);
            if !matches!(self.domain(*f).locate(p), Where::Outside) {
                return true;
            }
        }
        false
    }

    /// How near its cells a point a face holds within the tolerance can lie.
    fn on_face_reach(&self) -> f64 {
        let seeds = self.seeds();
        seeds.deflection + seeds.widest
    }

    /// [`Rays::holds`] by rays alone.
    fn by_rays(&self, p: Point3) -> Option<bool> {
        self.cast_from(p, false)
    }

    /// Whether the arena's solids hold `p`, by the parity of a ray's crossings, the first
    /// direction that says; with `faces_hold`, `None` first where a face holds `p` within the
    /// tolerance. The first ray's cells are those its search finds along the segment from `p`,
    /// within the search's pad of it, and so hold every cell as near `p` as a face holding it can
    /// be, wherever that reach is no wider than the pad: the faces are asked among them, with no
    /// search of their own.
    fn cast_from(&self, p: Point3, faces_hold: bool) -> Option<bool> {
        let seeds = self.seeds();
        let reach = &seeds.reach;
        let far = reach.min.dist(p).max(reach.max.dist(p)) + reach.diagonal() + 1.0;
        let mut ask_faces = faces_hold;
        if ask_faces && self.on_face_reach() > seeds.pad {
            let mut near = Vec::new();
            let pad = self.on_face_reach();
            seeds.tree.within(&Aabb { min: p, max: p }, pad, &mut near);
            if self.on_a_face(p, &near) {
                return None;
            }
            ask_faces = false;
        }
        for d in &DIRECTIONS {
            let Some(d) = Vec3::from_array(*d).unit() else {
                continue;
            };
            let range = (0.0, far);
            let near = self.cells_along(p, d, range);
            if ask_faces {
                if self.on_a_face(p, &near) {
                    return None;
                }
                ask_faces = false;
            }
            let hits = self.crossings_among(p, d, range, &near);
            let unclear =
                |h: &Hit| h.on_edge || h.t <= tol::LINEAR || h.normal.dot(d).abs() < tol::TANGENT;
            if !hits.iter().any(unclear) {
                return Some(hits.len() % 2 == 1);
            }
        }
        None
    }

    /// Where `p` lies against the arena's solids. A point no ray decides is one every ray leaves
    /// through a face, an edge or a touch at its start: a point of the boundary. As
    /// [`Rays::holds`], an affine image that put off its seeds builds them for the first point
    /// its source does not settle.
    pub fn side(&self, p: Point3) -> Side {
        match self.holds(p) {
            Some(true) => Side::Inside,
            Some(false) => Side::Outside,
            None => Side::On,
        }
    }

    /// Every crossing of the ray `o + t·d` with the arena's faces for `t` in `[t0, t1]`, nearest
    /// first, `t` measured along `d` made a unit. An affine image that put off its seeds builds
    /// them for its first ray (see [`Rays::new`]).
    pub fn cast(&self, o: Point3, d: Vec3, range: (f64, f64)) -> Result<Vec<Hit>> {
        let Some(d) = d.unit() else {
            return Err(Error::InvalidInput("a ray needs a direction".into()));
        };
        // Seeds from neighbouring triangles land on one crossing, and a crossing on an edge is on
        // both its faces.
        let mut hits = self.crossings(o, d, range);
        hits.dedup_by(|later, kept| later.t - kept.t <= tol::LINEAR);
        Ok(hits)
    }

    /// Every crossing along the unit ray, nearest first, once for each face it crosses.
    ///
    /// The cells say where to look, and no more: each face is searched over the stretches of the
    /// ray that pass one of its cells, and what is found there is every meeting of the line with
    /// the face's exact surface, by the intersection the booleans use. A chord across a curved
    /// face shallower than the mesh resolves is two crossings, as any other chord is.
    pub(crate) fn crossings(&self, o: Point3, d: Vec3, range: (f64, f64)) -> Vec<Hit> {
        let near = self.cells_along(o, d, range);
        self.crossings_among(o, d, range, &near)
    }

    /// The cells whose boxes, widened by the search's pad, the ray's range, as widened, passes.
    fn cells_along(&self, o: Point3, d: Vec3, (t0, t1): (f64, f64)) -> Vec<usize> {
        let seeds = self.seeds();
        let pad = seeds.pad;
        let mut near = Vec::new();
        seeds.tree.along(o, d, (t0 - pad, t1 + pad), pad, &mut near);
        near
    }

    /// [`Rays::crossings`], given the cells the ray's search finds.
    fn crossings_among(
        &self,
        o: Point3,
        d: Vec3,
        (t0, t1): (f64, f64),
        near: &[usize],
    ) -> Vec<Hit> {
        let seeds = self.seeds();
        let pad = seeds.pad;
        let (s0, s1) = (t0 - pad, t1 + pad);
        let (a, z) = (o + d * s0, o + d * s1);
        let mut stretches: BTreeMap<FaceId, Vec<(f64, f64)>> = BTreeMap::new();
        for &k in near {
            let (f, cell) = &seeds.cells[k];
            let (lo, hi) = match cell {
                Cell::Tri(tri) => {
                    if segment_triangle(a, z, tri).0 > pad {
                        continue;
                    }
                    // The surface over this triangle lies within the deflection of it, so the ray
                    // can meet it only this far past the triangle's own reach along the ray.
                    let along = tri.map(|v| (v - o).dot(d));
                    let lo = along.iter().copied().fold(f64::INFINITY, f64::min) - pad;
                    let hi = along.iter().copied().fold(f64::NEG_INFINITY, f64::max) + pad;
                    (lo, hi)
                }
                Cell::Box(bb) => match through_box(o, d, bb, pad) {
                    Some(span) => span,
                    None => continue,
                },
            };
            stretches
                .entry(*f)
                .or_default()
                .push((lo.max(s0), hi.min(s1)));
        }
        let line = Curve::Line(Line { origin: o, dir: d });
        let mut hits: Vec<Hit> = Vec::new();
        for (f, mut spans) in stretches {
            spans.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut merged: Vec<(f64, f64)> = Vec::new();
            for (lo, hi) in spans {
                match merged.last_mut() {
                    Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                    _ => merged.push((lo, hi)),
                }
            }
            let face = self.b.face(f);
            let s = &face.surface;
            for span in merged {
                // A ray that runs in the surface crosses it nowhere.
                let found = curve_surface(&line, span, s);
                for t in found.ts {
                    if t < t0 - ON || t > t1 + ON {
                        continue;
                    }
                    let q = o + d * t;
                    let dom = self.domain(f);
                    let (uv, on_edge) = match dom.locate(q) {
                        Where::Outside => continue,
                        Where::Inside(uv) => (uv, false),
                        Where::Boundary => (s.project(q), true),
                    };
                    hits.push(Hit {
                        t: t.clamp(t0, t1),
                        point: q,
                        face: f,
                        normal: dom.outward(uv),
                        on_edge,
                    });
                }
            }
        }
        hits.sort_by(|x, y| x.t.total_cmp(&y.t).then(x.face.cmp(&y.face)));
        self.touches(hits, o, d)
    }

    /// `hits` with each run on one face that the ray stays on between, a ray grazing the surface,
    /// as one touch. A grazing ray stays within [`ON`] of the surface over a stretch as long as
    /// the square root of that over the curvature, so its seeds settle anywhere along it; the touch
    /// is where the surface's normal turns square to the ray, which bisection finds exactly.
    fn touches(&self, hits: Vec<Hit>, o: Point3, d: Vec3) -> Vec<Hit> {
        let mut out: Vec<Hit> = Vec::with_capacity(hits.len());
        let mut i = 0;
        while i < hits.len() {
            let h = hits[i];
            let s = &self.b.face(h.face).surface;
            let foot = |t: f64| {
                let p = o + d * t;
                let uv = s.project(p);
                (uv, s.eval(uv.x, uv.y).dist(p))
            };
            let mut j = i;
            while j + 1 < hits.len() && hits[j + 1].face == h.face && {
                let t = 0.5 * (hits[j].t + hits[j + 1].t);
                !clear_of(s, o + d * t, ON) && foot(t).1 <= ON
            } {
                j += 1;
            }
            if j == i {
                out.push(h);
                i += 1;
                continue;
            }
            let square = |t: f64| {
                let (uv, _) = foot(t);
                s.normal(uv.x, uv.y).dot(d)
            };
            let (mut lo, mut hi) = (hits[i].t, hits[j].t);
            if square(lo).signum() != square(hi).signum() {
                for _ in 0..100 {
                    let mid = 0.5 * (lo + hi);
                    if square(mid).signum() == square(lo).signum() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            let t = 0.5 * (lo + hi);
            let (uv, _) = foot(t);
            let n = s.normal(uv.x, uv.y);
            out.push(Hit {
                t,
                point: o + d * t,
                face: h.face,
                normal: if self.b.face(h.face).reversed { -n } else { n },
                on_edge: hits[i..=j].iter().any(|x| x.on_edge),
            });
            i = j + 1;
        }
        out
    }
}

/// Whether `p` lies farther than `r` from every point of spline surface `s`, by the boxes of its
/// Bézier pieces, each the box of its own control points, which hold the piece since its weights
/// are positive (Piegl and Tiller, *The NURBS Book*, 2nd ed., 1997, §4.2): `p` farther than `r`
/// from each box is farther than that from the surface, so from its foot, which
/// [`Surface::project`] finds on the surface. A piece whose box comes that near is halved (de
/// Casteljau), each half in the box of its own control points, at most [`CLEAR_HALVINGS`] times
/// in all. False for any other surface, and where the halvings do not settle it.
///
/// [`Rays::touches`] asks it before projecting the middle between two crossings of one face onto
/// a spline surface, the costliest step of a ray through a stretched face: the middle of a chord
/// through such a face lies well inside it, and the answer is the one the projection would give.
fn clear_of(s: &Surface, p: Point3, r: f64) -> bool {
    let Surface::Nurbs(ns) = s else {
        return false;
    };
    let at = Aabb { min: p, max: p };
    let mut near = Vec::new();
    ns.patch_tree().within(&at, r, &mut near);
    // The tree's boxes are the pieces' own, in their order.
    let pieces = ns.beziers();
    let mut open: Vec<_> = near.iter().map(|&k| pieces[k].clone()).collect();
    let mut halvings = 0;
    while let Some(piece) = open.pop() {
        if box_gap(&piece.bbox(), &at) > r {
            continue;
        }
        if halvings == CLEAR_HALVINGS {
            return false;
        }
        halvings += 1;
        open.extend(piece.halves(piece.longer_in_u()));
    }
    true
}

/// The most pieces [`clear_of`] halves for one point.
const CLEAR_HALVINGS: usize = 64;

/// The stretch of the line `o + t·d` inside box `bb` widened by `pad` on every side, from the
/// slabs between each pair of its faces; `None` where it misses.
fn through_box(o: Point3, d: Vec3, bb: &Aabb, pad: f64) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for k in 0..3 {
        let (a, z) = (bb.min[k] - pad - o[k], bb.max[k] + pad - o[k]);
        if d[k] == 0.0 {
            if a > 0.0 || z < 0.0 {
                return None;
            }
            continue;
        }
        let (u, v) = (a / d[k], z / d[k]);
        lo = lo.max(u.min(v));
        hi = hi.min(u.max(v));
    }
    (lo <= hi).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        boolean,
        math::{Frame, Vec2},
        profile::{NamedSegment, Profile, ProfileLoop, Segment},
        sweep::extrude,
        sweep::{Helix, helix},
    };
    use crate::{measure, primitive};
    use std::f64::consts::{PI, TAU};

    /// `Rays` is unwind safe and `Unpin`, and neither `Send`, `Sync` nor ref unwind safe: its
    /// domains are shared on one thread, in cells. A trait that `T` has makes two impls of
    /// `Ambiguous` apply, and the call below fails to compile, so each `lacks` holds only while
    /// `Rays` lacks the trait.
    #[test]
    fn rays_keep_their_auto_traits() {
        use std::panic::{RefUnwindSafe, UnwindSafe};
        fn has<T: UnwindSafe + Unpin>() {}
        has::<Rays<'static>>();
        macro_rules! lacks {
            ($t:ty, $tr:path) => {{
                trait Ambiguous<A> {
                    fn lacks() {}
                }
                impl<T: ?Sized> Ambiguous<()> for T {}
                struct Has;
                impl<T: ?Sized + $tr> Ambiguous<Has> for T {}
                <$t as Ambiguous<_>>::lacks();
            }};
        }
        lacks!(Rays<'static>, Send);
        lacks!(Rays<'static>, Sync);
        lacks!(Rays<'static>, RefUnwindSafe);
    }

    #[test]
    fn a_point_clear_of_a_spline_surfaces_pieces_is_farther_than_its_foot() {
        // An ellipsoid and a sheared cylinder, their faces rational splines, and points drawn by a
        // fixed generator through their boxes and near their surfaces, against several reaches.
        let ellipsoid = primitive::ellipsoid(
            &frame([0.5, -0.25, 1.0], [0.3, 0.2, 0.9], [1.0, 0.0, 0.0]),
            Vec3::new(3.0, 1.0, 1.5),
            "e",
        )
        .unwrap();
        let rod = primitive::cylinder(&Frame::WORLD, 1.0, 4.0, "c").unwrap();
        let shear = crate::edit::Affine {
            m: [[1.0, 0.0, 0.6], [0.0, 2.0, 0.0], [0.0, 0.3, 1.0]],
            t: Vec3::new(0.25, 0.0, -1.0),
        };
        let sheared = crate::edit::affine(&rod, &shear).unwrap();
        let mut seed: u64 = 0x5eed_0005;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut cleared, mut asked) = (0, 0);
        for b in [&ellipsoid, &sheared] {
            let bb = measure::bbox(b);
            for f in b.face_ids() {
                let s = &b.face(f).surface;
                if !matches!(s, Surface::Nurbs(_)) {
                    continue;
                }
                for k in 0..200 {
                    let d = bb.max - bb.min;
                    let mut p = Vec3::new(
                        bb.min.x + d.x * next(),
                        bb.min.y + d.y * next(),
                        bb.min.z + d.z * next(),
                    );
                    if k % 4 == 0 {
                        // A point a hair off the surface.
                        let uv = s.project(p);
                        p = s.eval(uv.x, uv.y) + s.normal(uv.x, uv.y) * (1e-3 * next());
                    }
                    let uv = s.project(p);
                    let foot = s.eval(uv.x, uv.y).dist(p);
                    for r in [ON, 1e-3, 0.1] {
                        asked += 1;
                        if clear_of(s, p, r) {
                            cleared += 1;
                            assert!(foot > r, "{p:?} {foot} within {r}");
                        }
                    }
                }
            }
        }
        // Points well inside are cleared, so the test sees both answers.
        assert!(
            cleared > asked / 3 && cleared < asked,
            "{cleared} of {asked}"
        );
        // Not a spline surface: never clear.
        let plane = Surface::Plane(crate::geom::Plane {
            frame: Frame::WORLD,
        });
        assert!(!clear_of(&plane, Vec3::new(0.0, 0.0, 5.0), ON));
    }

    fn frame(origin: [f64; 3], z: [f64; 3], x: [f64; 3]) -> Frame {
        Frame::new(
            Vec3::from_array(origin),
            Vec3::from_array(z),
            Vec3::from_array(x),
        )
        .unwrap()
    }

    /// Points spread through `b`'s box grown by a tenth each way, by the Halton sequence in
    /// bases 2, 3 and 5.
    fn spread(b: &Brep, n: usize) -> Vec<Point3> {
        let bb = measure::bbox(b);
        let grow = (bb.max - bb.min) * 0.1;
        let (lo, hi) = (bb.min - grow, bb.max + grow);
        let radical = |mut i: usize, base: usize| {
            let (mut f, mut r) = (1.0, 0.0);
            while i > 0 {
                f /= base as f64;
                r += f * (i % base) as f64;
                i /= base;
            }
            r
        };
        (1..=n)
            .map(|i| {
                let u = Vec3::new(radical(i, 2), radical(i, 3), radical(i, 5));
                Vec3::new(
                    lo.x + (hi.x - lo.x) * u.x,
                    lo.y + (hi.y - lo.y) * u.y,
                    lo.z + (hi.z - lo.z) * u.z,
                )
            })
            .collect()
    }

    /// Points of the boundary, the seed mesh's corners on edges and inside faces, each with
    /// points stepped off it along its face's outward normal by each of `steps`.
    fn about_the_boundary(rays: &Rays, most: usize, steps: &[f64]) -> Vec<Point3> {
        let seed = mesh::seed_mesh(rays.b).unwrap();
        let m = &seed.mesh;
        let tris: Vec<(FaceId, [Point3; 3])> = m
            .faces
            .iter()
            .flat_map(|(f, range)| {
                m.triangles[range.clone()]
                    .iter()
                    .map(|t| (*f, t.map(|i| m.positions[i as usize])))
            })
            .collect();
        let every = (tris.len() / most).max(1);
        let mut out = Vec::new();
        for (f, tri) in tris.iter().step_by(every) {
            let dom = rays.domain(*f);
            for &q in tri {
                let n = dom.outward(dom.surface.project(q));
                out.extend(steps.iter().map(|&s| q + n * s));
            }
        }
        out
    }

    /// Whether the convex solid `b` takes the regions' way and answers as rays alone do, at
    /// points through its box and at and about its boundary, near its edges and corners too, on
    /// both sides of where the regions stop settling points.
    fn agrees_with_rays(b: &Brep, name: &str) {
        let fast = Rays::new(b).unwrap();
        assert!(fast.convex().is_some(), "{name} is proved convex");
        let mut slow = Rays::new(b).unwrap();
        slow.convex = OnceCell::from(None);
        let steps = [
            0.0, 5e-8, -5e-8, 2e-7, -2e-7, 4e-7, -4e-7, 1e-5, -1e-5, 1e-2, -1e-2,
        ];
        let mut points = spread(b, 600);
        points.extend(about_the_boundary(&fast, 60, &steps));
        for p in points {
            assert_eq!(fast.holds(p), slow.holds(p), "{name} at {p:?}");
            assert_eq!(fast.parity(p), slow.parity(p), "{name} at {p:?}");
        }
    }

    #[test]
    fn convex_solids_answer_from_their_faces_regions_as_rays_do() {
        let tilted = frame([1.0, -2.0, 0.5], [0.3, -0.4, 0.87], [1.0, 0.2, 0.0]);
        let block = primitive::block(&tilted, Vec3::new(3.0, 2.0, 1.5), "b").unwrap();
        agrees_with_rays(&block, "a turned block");
        let rod = primitive::cylinder(&tilted, 1.25, 4.0, "c").unwrap();
        agrees_with_rays(&rod, "a turned cylinder");
        let ball = primitive::sphere(
            &frame([2.0, 1.0, -1.0], [0.0, 0.6, 0.8], [1.0, 0.0, 0.0]),
            1.5,
            "s",
        )
        .unwrap();
        agrees_with_rays(&ball, "a ball");
        let frustum = primitive::cone(&tilted, 2.0, 0.75, 3.0, "k").unwrap();
        agrees_with_rays(&frustum, "a frustum");
        let tip = primitive::cone(&tilted, 1.5, 0.0, 2.5, "k").unwrap();
        agrees_with_rays(&tip, "a cone to an apex");

        // A rod through a block at a slant: elliptic arcs where it leaves the block's sides.
        let base = primitive::block(&Frame::WORLD, Vec3::new(4.0, 4.0, 3.0), "b").unwrap();
        let slant = frame([1.6, 2.2, -3.0], [0.25, 0.2, 1.0], [1.0, 0.0, 0.0]);
        let through = primitive::cylinder(&slant, 1.7, 6.0, "c").unwrap();
        let cut = boolean::intersection(&base, &through).unwrap();
        agrees_with_rays(&cut, "a block and a slanted rod in common");

        // Two balls' lens.
        let a = primitive::sphere(&Frame::WORLD, 2.0, "a").unwrap();
        let b = primitive::sphere(
            &frame([2.5, 0.3, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            1.6,
            "b",
        )
        .unwrap();
        let lens = boolean::intersection(&a, &b).unwrap();
        agrees_with_rays(&lens, "a lens");

        // Two rods crossing, their sides meeting along spline curves.
        let x = primitive::cylinder(
            &frame([-3.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            1.0,
            6.0,
            "x",
        )
        .unwrap();
        let y = primitive::cylinder(
            &frame([0.2, -3.0, 0.1], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]),
            1.2,
            6.0,
            "y",
        )
        .unwrap();
        let crossed = boolean::intersection(&x, &y).unwrap();
        agrees_with_rays(&crossed, "two crossing rods in common");

        // A block mirrored, whose frames turn left-handed if the mirror keeps their axes.
        let mut mirrored = block.clone();
        mirrored
            .transform_similar(
                [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                Vec3::new(0.5, 0.0, 0.0),
            )
            .unwrap();
        agrees_with_rays(&mirrored, "a mirrored block");
        let mut mirrored = frustum.clone();
        mirrored
            .transform_similar(
                [[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
                Vec3::new(0.0, 1.0, 0.0),
            )
            .unwrap();
        agrees_with_rays(&mirrored, "a frustum mirrored and doubled");
    }

    #[test]
    fn faces_found_by_their_boxes_are_crossed_where_their_mesh_finds_them() {
        let ring = primitive::torus(
            &frame([0.5, 0.0, 0.2], [0.2, 0.1, 1.0], [1.0, 0.0, 0.0]),
            3.0,
            1.0,
            "t",
        )
        .unwrap();
        let block = primitive::block(&Frame::WORLD, Vec3::new(4.0, 4.0, 2.0), "b").unwrap();
        let bore = primitive::cylinder(
            &frame([2.3, 2.0, -2.0], [0.1, 0.0, 1.0], [1.0, 0.0, 0.0]),
            0.8,
            6.0,
            "c",
        )
        .unwrap();
        let bored = boolean::difference(&block, &bore).unwrap();
        let tilted = frame([1.0, -2.0, 0.5], [0.3, -0.4, 0.87], [1.0, 0.2, 0.0]);
        let a = primitive::sphere(&Frame::WORLD, 2.0, "a").unwrap();
        let b = primitive::sphere(
            &frame([2.5, 0.3, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            1.6,
            "b",
        )
        .unwrap();
        let x = primitive::cylinder(
            &frame([-3.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            1.0,
            6.0,
            "x",
        )
        .unwrap();
        let y = primitive::cylinder(
            &frame([0.2, -3.0, 0.1], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]),
            1.2,
            6.0,
            "y",
        )
        .unwrap();
        let shapes = [
            (ring, "a torus"),
            (bored, "a bored block"),
            (
                primitive::cone(&tilted, 2.0, 0.75, 3.0, "k").unwrap(),
                "a frustum",
            ),
            (
                primitive::cone(&tilted, 1.5, 0.0, 2.5, "k").unwrap(),
                "a cone",
            ),
            (boolean::intersection(&a, &b).unwrap(), "a lens"),
            (boolean::union(&a, &b).unwrap(), "two balls joined"),
            (boolean::union(&x, &y).unwrap(), "two rods crossed"),
        ];
        for (b, name) in shapes {
            let mut boxed = Rays::new(&b).unwrap();
            boxed.convex = OnceCell::from(None);
            assert!(
                matches!(boxed.seeds().cells[0].1, Cell::Box(_)),
                "{name} is searched by boxes"
            );
            let mut meshed = Rays::new(&b).unwrap();
            meshed.seeds = OnceCell::from(Seeds::meshed(&b, tol::LINEAR).unwrap());
            meshed.convex = OnceCell::from(None);
            let bb = measure::bbox(&b);
            let middle = (bb.min + bb.max) * 0.5;
            for (k, o) in spread(&b, 200).into_iter().enumerate() {
                let d = DIRECTIONS[k % DIRECTIONS.len()];
                let d = (middle - o + Vec3::from_array(d)).unit().unwrap();
                let (x, y) = (
                    boxed.cast(o, d, (0.0, 100.0)),
                    meshed.cast(o, d, (0.0, 100.0)),
                );
                let ts = |h: &[Hit]| h.iter().map(|h| h.t).collect::<Vec<f64>>();
                let (x, y) = (ts(&x.unwrap()), ts(&y.unwrap()));
                assert_eq!(x.len(), y.len(), "{name} from {o:?}: {x:?} {y:?}");
                assert!(
                    x.iter().zip(&y).all(|(a, b)| (a - b).abs() <= 1e-9),
                    "{name}: {x:?} {y:?}"
                );
                assert_eq!(boxed.holds(o), meshed.holds(o), "{name} at {o:?}");
            }
        }
    }

    #[test]
    fn a_point_within_the_tolerance_of_a_face_is_on_the_boundary() {
        // A torus about z, tube 1 about the circle of radius 3: the point at angles `u` round
        // the axis and `v` round the tube, and the tube's outward normal there.
        let ring = primitive::torus(&Frame::WORLD, 3.0, 1.0, "t").unwrap();
        let rays = Rays::new(&ring).unwrap();
        for k in 0..40 {
            let (u, v) = (0.37 + 0.71 * k as f64, 0.13 + 1.31 * k as f64);
            let radial = Vec3::new(u.cos(), u.sin(), 0.0);
            let n = radial * v.cos() + Vec3::Z * v.sin();
            let q = radial * 3.0 + n;
            for (step, side) in [
                (0.0, Side::On),
                (0.5 * tol::LINEAR, Side::On),
                (-0.5 * tol::LINEAR, Side::On),
                (1e-4, Side::Outside),
                (-1e-4, Side::Inside),
            ] {
                assert_eq!(
                    rays.side(q + n * step),
                    side,
                    "{step} off the torus at ({u}, {v})"
                );
            }
        }
    }

    #[test]
    fn solids_that_are_not_convex_are_left_to_rays() {
        let ell = Profile::polygon(
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(3.0, 0.0),
                Vec2::new(3.0, 1.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 2.0),
                Vec2::new(0.0, 2.0),
            ],
            &["a", "b", "c", "d", "e", "f"],
        );
        let prism = extrude(&ell, &Frame::WORLD, 1.0, "l").unwrap();
        let block = primitive::block(&Frame::WORLD, Vec3::new(4.0, 4.0, 2.0), "b").unwrap();
        let bore = primitive::cylinder(
            &frame([2.3, 2.0, -2.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            0.8,
            4.0,
            "c",
        )
        .unwrap();
        let bored = boolean::difference(&block, &bore).unwrap();
        let ring = primitive::torus(&Frame::WORLD, 3.0, 1.0, "t").unwrap();
        // Two blocks that touch along an edge alone are one solid, not a convex one.
        let pair = boolean::union(
            &primitive::block(&Frame::WORLD, Vec3::new(2.0, 2.0, 2.0), "a").unwrap(),
            &primitive::block(
                &frame([2.0, 2.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
                Vec3::new(2.0, 2.0, 2.0),
                "b",
            )
            .unwrap(),
        );
        let mut shapes = vec![
            (prism, "an L prism"),
            (bored, "a bored block"),
            (ring, "a torus"),
        ];
        if let Ok(pair) = pair {
            shapes.push((pair, "two blocks along an edge"));
        }
        for (b, name) in shapes {
            assert!(
                Rays::new(&b).unwrap().convex().is_none(),
                "{name} is not convex"
            );
        }
    }

    #[test]
    fn a_ray_up_a_threaded_bore_meets_its_wall() {
        // A hex nut 7.6 tall, bored 4 in radius, a 60° thread ridge of pitch 1.2 joined inside it
        // for three turns from z = 2: the bore's wall left between the turns is a strip that winds
        // three times round, and a ray from inside the bore must cross it or a flank to leave.
        let seg = |segment, name: &str| NamedSegment::new(segment, name);
        let d: f64 = 6.8;
        let rc = 2.0 * d / 3f64.sqrt();
        let hex: Vec<Vec2> = (0..6)
            .map(|i| {
                let a = PI / 3.0 * i as f64;
                Vec2::new(rc * a.cos(), rc * a.sin())
            })
            .collect();
        let mut nut_profile = Profile::polygon(&hex, &["a", "b", "c", "d", "e", "f"]);
        nut_profile.loops.push(ProfileLoop {
            segments: vec![seg(
                Segment::Circle {
                    center: Vec2::ZERO,
                    radius: 4.0,
                    ccw: false,
                },
                "bore",
            )],
        });
        let nut = extrude(&nut_profile, &Frame::WORLD, 7.6, "nut").unwrap();
        let (pitch, major) = (1.2, 4.0);
        let minor = major - 0.6134 * pitch;
        let root = major + 0.1 * pitch;
        let half = |x: f64| (x - minor) * (PI / 6.0).tan();
        let tri = [
            Vec2::new(root, 2.0 - half(root)),
            Vec2::new(root, 2.0 + half(root)),
            Vec2::new(minor, 2.0),
        ];
        let ridge_profile = Profile {
            loops: vec![ProfileLoop {
                segments: (0..3)
                    .map(|i| {
                        seg(
                            Segment::Line {
                                a: tri[i],
                                b: tri[(i + 1) % 3],
                            },
                            "s",
                        )
                    })
                    .collect(),
            }],
        };
        let motion = Helix {
            origin: Point3::ZERO,
            axis: Vec3::Z,
            rise: pitch / TAU,
            sign: 1.0,
        };
        let meridian = Frame::new(Point3::ZERO, -Vec3::Y, Vec3::X).unwrap();
        let ridge = helix(&ridge_profile, &meridian, &motion, 3.0 * TAU, "hel").unwrap();
        let threaded = boolean::union(&nut, &ridge).unwrap();
        let rays = Rays::new(&threaded).unwrap();
        let a = 72.7f64.to_radians();
        let p = Point3::new(2.031 * a.cos(), 2.031 * a.sin(), 4.655);
        let dir = Vec3::new(0.3713, 0.5347, 0.7591);
        let hits = rays.cast(p, dir, (0.0, 1e6)).unwrap();
        let first = hits
            .first()
            .expect("the ray leaves the bore through something");
        assert!(
            first.normal.dot(dir) < 0.0,
            "the bore's first crossing enters the nut"
        );
    }
}
