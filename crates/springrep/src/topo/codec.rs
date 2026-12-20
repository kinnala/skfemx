//! [`Codec`] for the topology arena. A decoded arena keeps every id, so each name and every
//! reference into it holds; one whose ids point outside its own arrays is refused.

use std::sync::Arc;

use super::memo::{FaceMemo, Memos};
use super::*;
use crate::codec::{Codec, Reader, Writer, fields};

macro_rules! ids {
    ($($t:ident),*) => {$(
        impl Codec for $t {
            fn put(&self, w: &mut Writer) {
                self.0.put(w);
            }
            fn get(r: &mut Reader) -> Option<$t> {
                Some($t(u32::get(r)?))
            }
        }
    )*};
}
ids!(VertexId, EdgeId, CoedgeId, LoopId, FaceId, ShellId, SolidId);

fields!(FaceName { feature, face });
fields!(Vertex { point });
fields!(Edge {
    curve,
    range,
    start,
    end
});
fields!(Coedge {
    edge,
    reversed,
    pcurve,
    lp
});
fields!(Loop { coedges, face });
fields!(Face {
    surface,
    reversed,
    loops,
    names,
    shell
});
fields!(Shell { faces, solid });
fields!(Solid { shells, outer });
fields!(Tolerances { vertices, edges });

impl Codec for PCurve {
    fn put(&self, w: &mut Writer) {
        match self {
            PCurve::Affine { origin, dir } => {
                0u8.put(w);
                origin.put(w);
                dir.put(w);
            }
            PCurve::Projected { seed } => {
                1u8.put(w);
                seed.put(w);
            }
            PCurve::Spline { uv } => {
                2u8.put(w);
                uv.put(w);
            }
        }
    }
    fn get(r: &mut Reader) -> Option<PCurve> {
        Some(match u8::get(r)? {
            0 => PCurve::Affine {
                origin: Codec::get(r)?,
                dir: Codec::get(r)?,
            },
            1 => PCurve::Projected {
                seed: Codec::get(r)?,
            },
            2 => PCurve::Spline { uv: Codec::get(r)? },
            _ => return None,
        })
    }
}

/// What a face's memo has worked out that holds in any process: its volume share, its box, that
/// its loops are clean, and what a boolean reads from its trims. A boolean takes those trims from
/// the memo rather than working them out again, so a state read back must carry them, and share
/// each memo among the faces that shared it, to build what the state in memory would have. What
/// names other memos, by their process-local ids or by a hold on them, is left out: it only spares
/// the checker and the booleans work.
fn put_memo(m: &Arc<FaceMemo>, w: &mut Writer) {
    let at = Arc::as_ptr(m) as usize;
    if let Some(&i) = w.1.get(&at) {
        1u8.put(w);
        i.put(w);
        return;
    }
    let n = u32::try_from(w.1.len()).expect("fewer than 2³² memos");
    w.1.insert(at, n);
    0u8.put(w);
    m.volume
        .get()
        .map(|v| (v.anchor, (v.volume, v.vector_area)))
        .put(w);
    m.loose_box.get().copied().put(w);
    m.clean.get().is_some().put(w);
    match m.images.get() {
        None => 0u8.put(w),
        Some(i) => {
            1u8.put(w);
            i.put(w);
        }
    }
}

fn get_memo(r: &mut Reader) -> Option<Arc<FaceMemo>> {
    if bool::get(r)? {
        let i = u32::get(r)? as usize;
        return r.memos.get(i).cloned();
    }
    let volume: Option<(Point3, (f64, crate::math::Vec3))> = Codec::get(r)?;
    let loose_box: Option<crate::math::Aabb> = Codec::get(r)?;
    let clean = bool::get(r)?;
    let images: Option<crate::boolean::FaceImages> = Codec::get(r)?;
    let m = FaceMemo::default();
    if let Some((anchor, (volume, vector_area))) = volume {
        let _ = m.volume.set(super::FaceVolume {
            anchor,
            volume,
            vector_area,
        });
    }
    if let Some(b) = loose_box {
        let _ = m.loose_box.set(b);
    }
    if clean {
        let _ = m.clean.set(());
    }
    if let Some(i) = images {
        let _ = m.images.set(i);
    }
    let m = Arc::new(m);
    r.memos.push(m.clone());
    Some(m)
}

impl Codec for Brep {
    fn put(&self, w: &mut Writer) {
        let Brep {
            vertices,
            edges,
            coedges,
            loops,
            faces,
            shells,
            solids,
            memos,
            arena: _,
            tolerances,
            partners,
            beside,
            uses: _,
        } = self;
        vertices.put(w);
        edges.put(w);
        coedges.put(w);
        loops.put(w);
        faces.put(w);
        shells.put(w);
        solids.put(w);
        for m in &memos.0 {
            put_memo(m, w);
        }
        tolerances.put(w);
        partners.put(w);
        beside.put(w);
    }

    fn get(r: &mut Reader) -> Option<Brep> {
        let vertices: Vec<Vertex> = Codec::get(r)?;
        let edges: Vec<Edge> = Codec::get(r)?;
        let coedges: Vec<Coedge> = Codec::get(r)?;
        let loops: Vec<Loop> = Codec::get(r)?;
        let faces: Vec<Face> = Codec::get(r)?;
        let shells: Vec<Shell> = Codec::get(r)?;
        let solids: Vec<Solid> = Codec::get(r)?;
        let memos = (0..faces.len())
            .map(|_| get_memo(r))
            .collect::<Option<Vec<_>>>()?;
        let tolerances: Box<Tolerances> = Codec::get(r)?;
        let partners: BTreeMap<CoedgeId, CoedgeId> = Codec::get(r)?;
        let beside: BTreeMap<CoedgeId, CoedgeId> = Codec::get(r)?;
        let mut b = Brep {
            vertices,
            edges,
            coedges,
            loops,
            faces,
            shells,
            solids,
            memos: Memos(memos),
            arena: Default::default(),
            tolerances,
            partners,
            beside,
            uses: Vec::new(),
        };
        if !b.ids_in_range() {
            return None;
        }
        b.index_uses();
        Some(b)
    }
}

impl Brep {
    /// The arena's content as bytes, numbers by their bits, without its faces' names and without
    /// what has been worked out about it: two arenas give the same bytes exactly when every
    /// entity, every number to the last bit and every reference of one is the other's. Each item
    /// is written as [`Codec`] writes it, a length before every list and a tag before every
    /// variant, so no two contents give the same bytes; [`Codec`] reads every value back as it
    /// was (`codec::tests`), so the bytes hold all of each value. An edge's uses are worked out
    /// from its coedges.
    #[cfg(test)]
    pub(crate) fn content(&self) -> Vec<u8> {
        let Brep {
            vertices,
            edges,
            coedges,
            loops,
            faces,
            shells,
            solids,
            memos: _,
            arena: _,
            tolerances,
            partners,
            beside,
            uses: _,
        } = self;
        let mut w = Writer::default();
        vertices.put(&mut w);
        edges.put(&mut w);
        coedges.put(&mut w);
        loops.put(&mut w);
        faces.len().put(&mut w);
        for f in faces {
            let Face {
                surface,
                reversed,
                loops,
                names: _,
                shell,
            } = f;
            surface.put(&mut w);
            reversed.put(&mut w);
            loops.put(&mut w);
            shell.put(&mut w);
        }
        shells.put(&mut w);
        solids.put(&mut w);
        tolerances.put(&mut w);
        partners.put(&mut w);
        beside.put(&mut w);
        w.0
    }

    /// The bytes of everything [`Brep::coedge_uvs`] reads for coedge `c` besides the edge
    /// parameters asked for, numbers by their bits: its face's surface and sense; its edge's
    /// curve and range, and the edge's vertex where it has no curve; its sense and pcurve; whether
    /// it is alone in its loop, and if not the range, sense and pcurve of the coedges before and
    /// after it there, whose exact ends [`Brep::exact_beside`] reads; and the vertex of each pole
    /// edge of the face, which [`Brep::past_pole`] reads. Each item is written as [`Codec`] writes
    /// it, so two coedges give the same bytes only where all of those are the same. `None` where
    /// the face's surface, the edge's curve and the pcurves hold more than [`KEY_POINTS`] control
    /// points in all: writing them would cost more than the answer is worth keeping.
    pub(crate) fn uv_key(&self, c: CoedgeId) -> Option<Vec<u8>> {
        let co = self.coedge(c);
        let lp = self.lp(co.lp);
        let face = self.face(lp.face);
        let e = self.edge(co.edge);
        let cs = &lp.coedges;
        // The coedges before and after it, where it is not alone in its loop.
        let beside = match cs.iter().position(|&x| x == c) {
            Some(k) if cs.len() > 1 => {
                Some([cs[(k + cs.len() - 1) % cs.len()], cs[(k + 1) % cs.len()]])
            }
            _ => None,
        };
        let pcurves: usize = beside
            .iter()
            .flatten()
            .chain([&c])
            .map(|&x| pcurve_points(&self.coedge(x).pcurve))
            .sum();
        let points = surface_points(&face.surface) + e.curve.as_ref().map_or(0, curve_points);
        if points + pcurves > KEY_POINTS {
            return None;
        }
        let mut w = Writer(Vec::with_capacity(512), Default::default());
        face.surface.put(&mut w);
        face.reversed.put(&mut w);
        e.curve.put(&mut w);
        e.range.put(&mut w);
        if e.curve.is_none() {
            self.vertex(e.start).point.put(&mut w);
        }
        co.reversed.put(&mut w);
        co.pcurve.put(&mut w);
        match beside {
            Some(beside) => {
                1u8.put(&mut w);
                for other in beside {
                    let oc = self.coedge(other);
                    self.edge(oc.edge).range.put(&mut w);
                    oc.reversed.put(&mut w);
                    oc.pcurve.put(&mut w);
                }
            }
            _ => 0u8.put(&mut w),
        }
        // Written as the `Vec` of them is.
        let poles = self.face_poles(lp.face);
        poles.len().put(&mut w);
        for p in poles.iter() {
            p.put(&mut w);
        }
        Some(w.0)
    }

    /// The vertices of face `f`'s pole edges, in the order of its loops and coedges. A face of
    /// many loops asks for them once for each of its coedges, so they are kept in the arena's
    /// memo, which every change to the arena drops: they are what a pass over the face finds.
    pub(super) fn face_poles(&self, f: FaceId) -> Arc<[Point3]> {
        let anew = || -> Arc<[Point3]> {
            self.face(f)
                .loops
                .iter()
                .flat_map(|&l| &self.lp(l).coedges)
                .map(|&x| self.edge(self.coedge(x).edge))
                .filter(|x| x.curve.is_none())
                .map(|x| self.vertex(x.start).point)
                .collect()
        };
        if self.face(f).loops.len() <= 8 {
            return anew();
        }
        let kept = &self.arena().poles;
        if let Some(p) = kept.lock().ok().and_then(|k| k.get(&f).cloned()) {
            return p;
        }
        let p = anew();
        if let Ok(mut k) = kept.lock() {
            k.insert(f, p.clone());
        }
        p
    }

    /// Every id the arena holds names an entity of it.
    fn ids_in_range(&self) -> bool {
        let v = |id: VertexId| id.index() < self.vertices.len();
        let e = |id: EdgeId| id.index() < self.edges.len();
        let c = |id: CoedgeId| id.index() < self.coedges.len();
        let l = |id: LoopId| id.index() < self.loops.len();
        let f = |id: FaceId| id.index() < self.faces.len();
        let sh = |id: ShellId| id.index() < self.shells.len();
        let so = |id: SolidId| id.index() < self.solids.len();
        self.partners
            .iter()
            .chain(&self.beside)
            .all(|(&a, &b)| c(a) && c(b))
            && self.edges.iter().all(|x| v(x.start) && v(x.end))
            && self.coedges.iter().all(|x| e(x.edge) && l(x.lp))
            && self
                .loops
                .iter()
                .all(|x| f(x.face) && x.coedges.iter().all(|&i| c(i)))
            && self
                .faces
                .iter()
                .all(|x| x.loops.iter().all(|&i| l(i)) && x.shell.is_none_or(sh))
            && self
                .shells
                .iter()
                .all(|x| x.faces.iter().all(|&i| f(i)) && x.solid.is_none_or(so))
            && self.solids.iter().all(|x| x.shells.iter().all(|&i| sh(i)))
            && self.tolerances.vertices.keys().all(|&i| v(i))
            && self.tolerances.edges.keys().all(|&i| e(i))
    }
}

/// The most control points [`Brep::uv_key`] writes.
const KEY_POINTS: usize = 512;

/// The control points of a surface, of the curves it is made of, and of their surfaces.
fn surface_points(s: &Surface) -> usize {
    match s {
        Surface::Nurbs(n) => n.control_points().len(),
        Surface::Extrusion(x) => curve_points(&x.curve),
        Surface::Revolution(x) => curve_points(&x.curve),
        Surface::Ruled(x) => curve_points(&x.a) + curve_points(&x.b),
        _ => 0,
    }
}

/// The control points of a curve, and of an intersection curve's surfaces.
fn curve_points(c: &Curve) -> usize {
    match c {
        Curve::BSpline(b) => b.control_points().len(),
        Curve::Nurbs(n) => n.control_points().len(),
        Curve::Intersection(x) => {
            x.approx.control_points().len()
                + surface_points(&x.surfaces[0])
                + surface_points(&x.surfaces[1])
        }
        _ => 0,
    }
}

/// The control points of a pcurve's spline.
fn pcurve_points(p: &PCurve) -> usize {
    match p {
        PCurve::Spline { uv } => uv.control_points().len(),
        _ => 0,
    }
}
