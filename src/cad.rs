//! Programmable CAD on the vendored springrep kernel (Cargo feature `cad`).
//!
//! A thin layer: `Brep` holds an immutable solid (or several), and the
//! `cad_*` functions build new ones. Faces are numbered by their position in
//! `Brep::face_ids()`; `Brep.faces()` gives each face's names in that order.
//! The Python API is `skfemx.cad`; angles here are in radians.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use springrep::{
    blend, boolean, check, codec, edit,
    loft::{self, Section},
    math::{Frame, Point3, Transform, Vec2, Vec3},
    measure,
    mesh::{self, MeshOptions},
    primitive,
    profile::{NamedSegment, PointsInterp, Profile, ProfileLoop, Segment},
    rays::Rays,
    step, sweep,
    topo::{Brep, FaceId},
};

pyo3::create_exception!(_core, CadError, PyValueError, "A CAD operation failed in the springrep kernel.");

fn cad_err(e: springrep::Error) -> PyErr {
    CadError::new_err(e.to_string())
}

fn invalid(msg: impl Into<String>) -> PyErr {
    CadError::new_err(msg.into())
}

/// The vendored kernel's manifest, written by `scripts/vendor_springrep.py`.
const MANIFEST: &str = include_str!("../crates/springrep/Cargo.toml");

/// The vendored kernel's version and the digest of its sources (patches
/// included).
#[pyfunction]
pub fn springrep_version() -> (String, &'static str) {
    let version = MANIFEST
        .lines()
        .find_map(|l| l.strip_prefix("version = "))
        .map_or("unknown", |v| v.trim_matches('"'));
    (version.to_string(), springrep::SOURCE)
}

/* ----------------------------------------------------------------------- */
/* Conversions                                                             */
/* ----------------------------------------------------------------------- */

type FrameArg = ([f64; 3], [f64; 3], [f64; 3]);

fn v3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

/// A frame from (origin, z axis, a hint for the x axis).
fn frame((o, z, x): FrameArg) -> PyResult<Frame> {
    Frame::new(v3(o), v3(z), v3(x)).map_err(cad_err)
}

/// One segment of a profile loop as Python sends it: `(kind, numbers, name)`.
type SegArg = (String, Vec<f64>, String);

fn pairs(nums: &[f64]) -> PyResult<Vec<Vec2>> {
    if nums.len() % 2 != 0 || nums.len() < 6 {
        return Err(invalid("a point loop needs at least three (x, y) points"));
    }
    Ok(nums.chunks(2).map(|c| Vec2::new(c[0], c[1])).collect())
}

fn want(kind: &str, nums: &[f64], n: usize) -> PyResult<()> {
    if nums.len() == n {
        Ok(())
    } else {
        Err(invalid(format!("a {kind} segment takes {n} numbers, not {}", nums.len())))
    }
}

/// A loop: segments end to end (`line`, `arc`, `circle`), or a single
/// `polyline`, `spline` or `smooth` segment through points.
fn profile_loop(segs: &[SegArg]) -> PyResult<ProfileLoop> {
    if let [(kind, nums, name)] = segs {
        let interp = match kind.as_str() {
            "polyline" => Some(PointsInterp::Polyline),
            "spline" => Some(PointsInterp::PeriodicSpline),
            "smooth" => {
                let (corner, pts) = nums.split_last().ok_or_else(|| invalid("a smooth loop needs points"))?;
                let p = Profile::points(&pairs(pts)?, PointsInterp::Smooth { corner: *corner }, name).map_err(cad_err)?;
                return p.loops.into_iter().next().ok_or_else(|| invalid("empty loop"));
            }
            _ => None,
        };
        if let Some(interp) = interp {
            let p = Profile::points(&pairs(nums)?, interp, name).map_err(cad_err)?;
            return p.loops.into_iter().next().ok_or_else(|| invalid("empty loop"));
        }
    }
    let mut out = Vec::with_capacity(segs.len());
    for (kind, n, name) in segs {
        let seg = match kind.as_str() {
            "line" => {
                want(kind, n, 4)?;
                Segment::Line { a: Vec2::new(n[0], n[1]), b: Vec2::new(n[2], n[3]) }
            }
            "arc" => {
                want(kind, n, 5)?;
                Segment::Arc { center: Vec2::new(n[0], n[1]), radius: n[2], start: n[3], sweep: n[4] }
            }
            "circle" => {
                want(kind, n, 3)?;
                Segment::Circle { center: Vec2::new(n[0], n[1]), radius: n[2], ccw: true }
            }
            _ => return Err(invalid(format!("unknown profile segment {kind:?}"))),
        };
        out.push(NamedSegment::new(seg, name.as_str()));
    }
    Ok(ProfileLoop { segments: out })
}

/// A profile: the first loop is the outline, the others are holes.
fn profile(loops: &[Vec<SegArg>]) -> PyResult<Profile> {
    if loops.is_empty() {
        return Err(invalid("a profile needs a loop"));
    }
    let loops = loops.iter().map(|l| profile_loop(l)).collect::<PyResult<Vec<_>>>()?;
    Ok(Profile { loops })
}

fn to2d<'py, T: numpy::Element>(py: Python<'py>, rows: usize, cols: usize, v: Vec<T>) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((rows, cols), v).unwrap().into_pyarray(py)
}

/* ----------------------------------------------------------------------- */
/* Brep                                                                    */
/* ----------------------------------------------------------------------- */

/// An immutable B-rep: one or more solids, their faces named by history.
#[pyclass(name = "Brep", module = "skfemx._core", frozen)]
pub struct PyBrep {
    pub b: Arc<Brep>,
}

impl PyBrep {
    fn new(b: Brep) -> PyBrep {
        PyBrep { b: Arc::new(b) }
    }

    fn face_list(&self) -> Vec<FaceId> {
        self.b.face_ids().collect()
    }

    fn face_index(&self) -> BTreeMap<FaceId, usize> {
        self.b.face_ids().enumerate().map(|(i, f)| (f, i)).collect()
    }

    fn faces_at(&self, idx: &[usize]) -> PyResult<Vec<FaceId>> {
        let all = self.face_list();
        idx.iter()
            .map(|&i| all.get(i).copied().ok_or_else(|| invalid(format!("no face {i}: the solid has {}", all.len()))))
            .collect()
    }
}

#[pymethods]
impl PyBrep {
    /// Each face's names, in face order.
    fn faces(&self) -> Vec<Vec<String>> {
        self.b.face_ids().map(|f| self.b.face(f).names.iter().map(ToString::to_string).collect()).collect()
    }

    fn nsolids(&self) -> usize {
        self.b.solid_ids().count()
    }

    fn volume(&self) -> f64 {
        measure::volume(&self.b)
    }

    fn area(&self) -> f64 {
        measure::area(&self.b)
    }

    fn face_areas(&self) -> Vec<f64> {
        self.b.face_ids().map(|f| measure::face_area(&self.b, f)).collect()
    }

    /// (volume, centre, inertia tensor about the centre) for unit density.
    fn mass_properties(&self) -> (f64, [f64; 3], [[f64; 3]; 3]) {
        let m = measure::mass_properties(&self.b);
        (m.volume, m.centre.to_array(), m.inertia)
    }

    /// The tight bounding box: (min, max).
    fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        let a = measure::bbox(&self.b);
        (a.min.to_array(), a.max.to_array())
    }

    /// The validity checker's findings; empty for a valid solid.
    fn check(&self) -> Vec<String> {
        check::check(&self.b).into_iter().map(|i| i.message).collect()
    }

    /// A watertight triangulation within `linear` of the exact geometry:
    /// positions (n, 3), triangles (m, 3) and each triangle's face.
    #[pyo3(signature = (linear, angular=0.5))]
    fn tessellate<'py>(
        &self,
        py: Python<'py>,
        linear: f64,
        angular: f64,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i64>>, Bound<'py, PyArray1<i64>>)> {
        let m = mesh::tessellate(&self.b, &MeshOptions::new(linear, angular)).map_err(cad_err)?;
        let index = self.face_index();
        let mut face = vec![-1i64; m.triangles.len()];
        for (f, range) in &m.faces {
            let k = index.get(f).map_or(-1, |&k| k as i64);
            face[range.clone()].fill(k);
        }
        let xyz: Vec<f64> = m.positions.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
        let tri: Vec<i64> = m.triangles.iter().flat_map(|t| t.map(i64::from)).collect();
        Ok((to2d(py, m.positions.len(), 3, xyz), to2d(py, m.triangles.len(), 3, tri), face.into_pyarray(py)))
    }

    /// The edges between faces as polylines within `linear`: a list of
    /// (points (k, 3), the faces it joins). Seams, where a face meets
    /// itself, and poles are left out.
    #[pyo3(signature = (linear, angular=0.5))]
    fn edges<'py>(&self, py: Python<'py>, linear: f64, angular: f64) -> Vec<(Bound<'py, PyArray2<f64>>, Vec<usize>)> {
        let opt = MeshOptions::new(linear, angular);
        let index = self.face_index();
        let mut out = Vec::new();
        for e in self.b.edge_ids() {
            let ed = self.b.edge(e);
            let Some(curve) = &ed.curve else { continue };
            let mut faces: Vec<usize> =
                self.b.edge_uses(e).iter().filter_map(|&c| index.get(&self.b.coedge_face(c)).copied()).collect();
            faces.dedup();
            if faces.len() == 1 && self.b.edge_uses(e).len() == 2 {
                continue; // a seam
            }
            let ts = mesh::edge_params(curve, ed.range.0, ed.range.1, &opt);
            let xyz: Vec<f64> = ts.iter().flat_map(|&t| curve.eval(t).to_array()).collect();
            out.push((to2d(py, ts.len(), 3, xyz), faces));
        }
        out
    }

    /// For each point (n, 3): 1 inside, 0 outside, -1 on the boundary or
    /// undecided.
    fn holds<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<i8>>> {
        let p = points.as_array();
        if p.ncols() != 3 {
            return Err(invalid("points must have shape (n, 3)"));
        }
        let rays = Rays::new(&self.b).map_err(cad_err)?;
        let out: Vec<i8> = p
            .rows()
            .into_iter()
            .map(|r| match rays.holds(Point3::new(r[0], r[1], r[2])) {
                Some(true) => 1,
                Some(false) => 0,
                None => -1,
            })
            .collect();
        Ok(out.into_pyarray(py))
    }

    /// The solid moved rigidly: rotation `r` (rows), then translation `t`.
    fn rigid(&self, r: [[f64; 3]; 3], t: [f64; 3]) -> PyResult<PyBrep> {
        let tr = Transform::rigid(r, v3(t)).map_err(cad_err)?;
        let mut b = (*self.b).clone();
        b.transform(&tr);
        Ok(PyBrep::new(b))
    }

    /// The solid under a similarity `x -> m x + t` (uniform scale times a
    /// rotation or a mirror).
    fn similar(&self, m: [[f64; 3]; 3], t: [f64; 3]) -> PyResult<PyBrep> {
        let mut b = (*self.b).clone();
        b.transform_similar(m, v3(t)).map_err(cad_err)?;
        Ok(PyBrep::new(b))
    }

    /// STEP AP214 text; each face carries its names.
    fn to_step(&self, name: &str) -> PyResult<String> {
        step::write(&self.b, name).map_err(cad_err)
    }

    /// springrep's binary encoding (`codec`).
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &codec::to_bytes(std::slice::from_ref(&*self.b)))
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<PyBrep> {
        let mut v = codec::from_bytes(data).ok_or_else(|| invalid("not a springrep encoding"))?;
        if v.len() != 1 {
            return Err(invalid("the encoding holds no single arena"));
        }
        Ok(PyBrep::new(v.remove(0)))
    }

    /// A digest of the encoding, for caching (stable within one build).
    fn digest(&self) -> String {
        let mut h = std::hash::DefaultHasher::new();
        codec::to_bytes(std::slice::from_ref(&*self.b)).hash(&mut h);
        format!("{:016x}", h.finish())
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let ctor = py.get_type::<PyBrep>().getattr("from_bytes")?;
        let data = slf.get().to_bytes(py);
        Ok((ctor, PyTuple::new(py, [data])?))
    }

    fn __repr__(&self) -> String {
        format!("<Brep: {} solid(s), {} faces>", self.nsolids(), self.b.face_count())
    }
}

/* ----------------------------------------------------------------------- */
/* Building                                                                */
/* ----------------------------------------------------------------------- */

#[pyfunction]
fn cad_extrude(loops: Vec<Vec<SegArg>>, frame_: FrameArg, distance: f64, name: &str) -> PyResult<PyBrep> {
    sweep::extrude(&profile(&loops)?, &frame(frame_)?, distance, name).map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_revolve(
    loops: Vec<Vec<SegArg>>,
    frame_: FrameArg,
    origin: [f64; 3],
    axis: [f64; 3],
    angle: f64,
    name: &str,
) -> PyResult<PyBrep> {
    sweep::revolve(&profile(&loops)?, &frame(frame_)?, v3(origin), v3(axis), angle, name)
        .map(PyBrep::new)
        .map_err(cad_err)
}

#[pyfunction]
fn cad_loft(sections: Vec<(Vec<Vec<SegArg>>, FrameArg)>, ruled: bool, name: &str) -> PyResult<PyBrep> {
    let s = sections
        .iter()
        .map(|(l, f)| Ok(Section::new(profile(l)?, frame(*f)?)))
        .collect::<PyResult<Vec<_>>>()?;
    loft::loft(&s, ruled, name).map(PyBrep::new).map_err(cad_err)
}

/// `block` [sx, sy, sz] (a corner at the frame's origin), `cylinder`
/// [radius, height], `sphere` [radius], `ellipsoid` [a, b, c], `torus`
/// [major, minor], `cone` [bottom radius, top radius, height].
#[pyfunction]
fn cad_primitive(kind: &str, frame_: FrameArg, p: Vec<f64>, name: &str) -> PyResult<PyBrep> {
    let f = frame(frame_)?;
    let n = match kind {
        "block" | "ellipsoid" | "cone" => 3,
        "cylinder" | "torus" => 2,
        "sphere" => 1,
        _ => return Err(invalid(format!("unknown primitive {kind:?}"))),
    };
    if p.len() != n {
        return Err(invalid(format!("{kind} takes {n} numbers, not {}", p.len())));
    }
    let r = match kind {
        "block" => primitive::block(&f, Vec3::new(p[0], p[1], p[2]), name),
        "cylinder" => primitive::cylinder(&f, p[0], p[1], name),
        "sphere" => primitive::sphere(&f, p[0], name),
        "ellipsoid" => primitive::ellipsoid(&f, Vec3::new(p[0], p[1], p[2]), name),
        "torus" => primitive::torus(&f, p[0], p[1], name),
        _ => primitive::cone(&f, p[0], p[1], p[2], name),
    };
    r.map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_boolean(a: &PyBrep, b: &PyBrep, op: &str) -> PyResult<PyBrep> {
    let r = match op {
        "union" => boolean::union(&a.b, &b.b),
        "difference" => boolean::difference(&a.b, &b.b),
        "intersection" => boolean::intersection(&a.b, &b.b),
        _ => return Err(invalid(format!("unknown boolean {op:?}"))),
    };
    r.map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_union_all(parts: Vec<PyRef<'_, PyBrep>>) -> PyResult<PyBrep> {
    let refs: Vec<&Brep> = parts.iter().map(|p| &*p.b).collect();
    boolean::union_all(&refs).map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_difference_all(target: &PyBrep, tools: Vec<PyRef<'_, PyBrep>>) -> PyResult<PyBrep> {
    let refs: Vec<&Brep> = tools.iter().map(|p| &*p.b).collect();
    boolean::difference_all(&target.b, &refs).map(PyBrep::new).map_err(cad_err)
}

fn name_pairs(pairs: &[(String, String)]) -> Vec<(&str, &str)> {
    pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect()
}

/// Round the edges where the faces named by each pair meet.
#[pyfunction]
fn cad_fillet(b: &PyBrep, pairs: Vec<(String, String)>, radius: f64, name: &str) -> PyResult<PyBrep> {
    blend::fillet(&b.b, &name_pairs(&pairs), radius, name).map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_chamfer(b: &PyBrep, pairs: Vec<(String, String)>, distance: f64, name: &str) -> PyResult<PyBrep> {
    blend::chamfer(&b.b, &name_pairs(&pairs), distance, name).map(PyBrep::new).map_err(cad_err)
}

/// Hollow to a wall `thickness` thick, open through the faces `open`.
#[pyfunction]
fn cad_shell(b: &PyBrep, open: Vec<usize>, thickness: f64, inward: bool, name: &str) -> PyResult<PyBrep> {
    let faces = b.faces_at(&open)?;
    let wall = if inward { edit::Wall::Inward } else { edit::Wall::Outward };
    edit::shell(&b.b, &faces, thickness, wall, name).map(PyBrep::new).map_err(cad_err)
}

#[pyfunction]
fn cad_offset(b: &PyBrep, distance: f64, name: &str) -> PyResult<PyBrep> {
    edit::offset(&b.b, distance, name).map(PyBrep::new).map_err(cad_err)
}

/// Turn `faces` about their lines on the neutral plane (the frame's xy plane,
/// pull along its z) by `angle`.
#[pyfunction]
fn cad_draft(b: &PyBrep, faces: Vec<usize>, neutral: FrameArg, angle: f64) -> PyResult<PyBrep> {
    let f = b.faces_at(&faces)?;
    edit::draft(&b.b, &f, &frame(neutral)?, angle).map(PyBrep::new).map_err(cad_err)
}

/// Parts kept apart with conformal contact faces: (parts, each part's face
/// sources as indices into the input part's faces, contacts as
/// (part a, face a, part b, face b)).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn cad_imprint(
    parts: Vec<PyRef<'_, PyBrep>>,
    glue: &str,
) -> PyResult<(Vec<PyBrep>, Vec<Vec<usize>>, Vec<(usize, usize, usize, usize)>)> {
    let glue = match glue {
        "off" => boolean::Glue::Off,
        "partial" => boolean::Glue::Partial,
        "full" => boolean::Glue::Full,
        _ => return Err(invalid(format!("glue must be 'off', 'partial' or 'full', not {glue:?}"))),
    };
    let refs: Vec<&Brep> = parts.iter().map(|p| &*p.b).collect();
    let r = boolean::imprint(&refs, glue).map_err(cad_err)?;
    let inputs: Vec<BTreeMap<FaceId, usize>> = parts.iter().map(|p| p.face_index()).collect();
    let out: Vec<PyBrep> = r.parts.into_iter().map(PyBrep::new).collect();
    let indices: Vec<BTreeMap<FaceId, usize>> = out.iter().map(PyBrep::face_index).collect();
    let sources = r
        .sources
        .iter()
        .enumerate()
        .map(|(i, s)| s.iter().map(|f| inputs[i].get(f).copied().unwrap_or(usize::MAX)).collect())
        .collect();
    let contacts = r
        .contacts
        .iter()
        .map(|c| (c.a.0, indices[c.a.0][&c.a.1], c.b.0, indices[c.b.0][&c.b.1]))
        .collect();
    Ok((out, sources, contacts))
}

/// The solids of a STEP file, united, every face named `name.<entity name>`
/// or carrying the names the file gives it.
#[pyfunction]
fn cad_read_step(data: &[u8], name: &str) -> PyResult<PyBrep> {
    step::read_part(data, name).map(PyBrep::new).map_err(cad_err)
}

/* ----------------------------------------------------------------------- */
/* Tetrahedral meshing (delmesh) of springrep solids                       */
/* ----------------------------------------------------------------------- */

/// A springrep arena as the mesher sees it: inside where a solid holds the
/// point, the boundary patches being the arena's faces (in face order).
struct CadDomain<'a> {
    b: &'a Brep,
    rays: Rays<'a>,
    index: BTreeMap<FaceId, usize>,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl<'a> CadDomain<'a> {
    fn new(b: &'a Brep) -> PyResult<CadDomain<'a>> {
        let rays = Rays::new(b).map_err(cad_err)?;
        let bb = measure::bbox(b);
        Ok(CadDomain {
            b,
            rays,
            index: b.face_ids().enumerate().map(|(i, f)| (f, i)).collect(),
            lo: bb.min.to_array(),
            hi: bb.max.to_array(),
        })
    }
}

impl delmesh::domain::Domain for CadDomain<'_> {
    fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        (self.lo, self.hi)
    }

    fn label(&self, p: &[f64; 3]) -> u32 {
        (self.rays.holds(v3(*p)) == Some(true)) as u32
    }

    fn first_crossing(&self, a: &[f64; 3], b: &[f64; 3]) -> Option<([f64; 3], u32)> {
        let d = Vec3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let len = d.norm();
        if !(len > 0.0) || !len.is_finite() {
            return None;
        }
        let hits = self.rays.cast(v3(*a), d, (0.0, len)).ok()?;
        let h = hits.first()?;
        Some((h.point.to_array(), *self.index.get(&h.face)? as u32))
    }

    fn patch_near(&self, p: &[f64; 3]) -> u32 {
        measure::face_at(self.b, v3(*p)).and_then(|(f, _)| self.index.get(&f).copied()).unwrap_or(0) as u32
    }

    fn seeds(&self, spacing: f64) -> Vec<([f64; 3], u32)> {
        let size = ((0..3).map(|k| (self.hi[k] - self.lo[k]).powi(2)).sum::<f64>()).sqrt();
        let lin = (spacing * 0.05).clamp(1e-4 * size, 1e-2 * size);
        let Ok(m) = mesh::tessellate(self.b, &MeshOptions::within(lin)) else {
            return vec![];
        };
        let mut out = Vec::new();
        let mut seen = vec![false; m.positions.len()];
        for (f, range) in &m.faces {
            let patch = self.index.get(f).copied().unwrap_or(0) as u32;
            for t in &m.triangles[range.clone()] {
                for &v in t {
                    if !std::mem::replace(&mut seen[v as usize], true) {
                        out.push((m.positions[v as usize].to_array(), patch));
                    }
                }
            }
        }
        delmesh::domain::thin(out, spacing)
    }
}

/// A tetrahedral mesh of the solid by Delaunay refinement (`delmesh`):
/// `points` (n, 3), `tets` (m, 4), boundary `faces` (k, 3) with their face
/// index `face_patch`, `point_patch` (-1 off the boundary) and `stats`.
///
/// Sizes: the smallest of `h`, the `grid` (lo, step, dims, values in x-fastest
/// order) and the `background` mesh (points, tets, vertex values; graded with
/// `gradation` when given).
#[pyfunction]
#[pyo3(signature = (b, h, facet_angle=25.0, facet_distance=None, radius_edge=2.0, max_vertices=2_000_000,
                    grid=None, background=None, gradation=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cad_mesh<'py>(
    py: Python<'py>,
    b: &PyBrep,
    h: f64,
    facet_angle: f64,
    facet_distance: Option<f64>,
    radius_edge: f64,
    max_vertices: usize,
    grid: Option<([f64; 3], [f64; 3], [usize; 3], PyReadonlyArray1<'py, f64>)>,
    background: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>, PyReadonlyArray1<'py, f64>)>,
    gradation: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use delmesh::size::{graded, Background, Grid, SizeField};
    if !(h > 0.0) {
        return Err(invalid("the element size h must be positive"));
    }
    let mut size = SizeField::uniform(h);
    if let Some((lo, step, dims, values)) = grid {
        let values = values.as_array().to_vec();
        if values.len() != dims[0] * dims[1] * dims[2] || dims.contains(&0) {
            return Err(invalid("grid values do not match its dimensions"));
        }
        size.grid = Some(Grid { lo, step, dims, values });
    }
    if let Some((pts, tets, vals)) = background {
        let pts: Vec<[f64; 3]> = pts.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
        let tets: Vec<[u32; 4]> =
            tets.as_array().rows().into_iter().map(|r| [r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32]).collect();
        let mut vals = vals.as_array().to_vec();
        if vals.len() != pts.len() {
            return Err(invalid("one background size per background point"));
        }
        if let Some(g) = gradation {
            let mut edges = std::collections::BTreeSet::new();
            for t in &tets {
                for a in 0..4 {
                    for c in a + 1..4 {
                        edges.insert([t[a].min(t[c]), t[a].max(t[c])]);
                    }
                }
            }
            let edges: Vec<[u32; 2]> = edges.into_iter().collect();
            vals = graded(&pts, &edges, &vals, g);
        }
        size.background = Some(Background::new(pts, tets, vals));
    }
    let crit = delmesh::refine::Criteria {
        facet_angle,
        facet_distance: facet_distance.unwrap_or(f64::INFINITY),
        radius_edge,
        max_vertices,
    };
    let dom = CadDomain::new(&b.b)?;
    let m = delmesh::refine::mesh(&dom, &size, &crit).map_err(|e| CadError::new_err(format!("meshing: {e}")))?;
    let d = PyDict::new(py);
    let xyz: Vec<f64> = m.points.iter().flatten().copied().collect();
    let tets: Vec<i64> = m.tets.iter().flat_map(|t| t.map(i64::from)).collect();
    let faces: Vec<i64> = m.faces.iter().flat_map(|f| f.map(i64::from)).collect();
    d.set_item("points", to2d(py, m.points.len(), 3, xyz))?;
    d.set_item("tets", to2d(py, m.tets.len(), 4, tets))?;
    d.set_item("faces", to2d(py, m.faces.len(), 3, faces))?;
    d.set_item("face_patch", m.face_patch.iter().map(|&p| p as i64).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item(
        "point_patch",
        m.point_patch.iter().map(|p| p.map_or(-1, |x| x as i64)).collect::<Vec<_>>().into_pyarray(py),
    )?;
    let st = PyDict::new(py);
    st.set_item("surface_points", m.stats.surface_points)?;
    st.set_item("volume_points", m.stats.volume_points)?;
    st.set_item("encroachments", m.stats.encroachments)?;
    st.set_item("manifold_rounds", m.stats.manifold_rounds)?;
    st.set_item("non_manifold", m.stats.non_manifold)?;
    st.set_item("facet_reasons", m.stats.facet_reasons.to_vec())?;
    st.set_item("cell_reasons", m.stats.cell_reasons.to_vec())?;
    d.set_item("stats", st)?;
    Ok(d)
}

/// The nearest points of `points` (n, 3) on the shape. Point `i` goes to
/// the entity `sets[groups[i]] = (faces, any)` names: with `any`, or one
/// face, the nearest point of those faces; for two faces, of the edges
/// joining them; for three or more, of the vertices they share. When the
/// faces share no such edge or vertex, of the faces themselves.
#[pyfunction]
fn cad_project<'py>(
    py: Python<'py>,
    b: &PyBrep,
    points: PyReadonlyArray2<'py, f64>,
    groups: PyReadonlyArray1<'py, i64>,
    sets: Vec<(Vec<usize>, bool)>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    use springrep::distance::{Nearest, Selection};
    let brep = &*b.b;
    let faces = b.face_list();
    let p = points.as_array();
    let g = groups.as_array();
    if p.ncols() != 3 || g.len() != p.nrows() {
        return Err(invalid("points (n, 3) and one group per point"));
    }
    // the faces each edge joins, and each vertex touches
    let mut edge_faces: BTreeMap<springrep::topo::EdgeId, Vec<usize>> = BTreeMap::new();
    let index = b.face_index();
    for e in brep.edge_ids() {
        if brep.edge(e).is_degenerate() {
            continue;
        }
        let mut fs: Vec<usize> = brep.edge_uses(e).iter().filter_map(|&c| index.get(&brep.coedge_face(c)).copied()).collect();
        fs.sort_unstable();
        fs.dedup();
        edge_faces.insert(e, fs);
    }
    let mut vertex_faces: BTreeMap<springrep::topo::VertexId, Vec<usize>> = BTreeMap::new();
    for (&e, fs) in &edge_faces {
        let ed = brep.edge(e);
        for v in [ed.start, ed.end] {
            let entry = vertex_faces.entry(v).or_default();
            entry.extend(fs);
            entry.sort_unstable();
            entry.dedup();
        }
    }
    enum Target<'a> {
        Near(Nearest<'a>),
        Vertices(Vec<[f64; 3]>),
    }
    let mut targets = Vec::with_capacity(sets.len());
    for (set, any) in &sets {
        if set.iter().any(|&f| f >= faces.len()) {
            return Err(invalid("a face index out of range"));
        }
        let face_sel = || Selection::faces(set.iter().map(|&f| faces[f]));
        let sel = if *any || set.len() <= 1 {
            Some(face_sel())
        } else if set.len() == 2 {
            let es: Vec<_> = edge_faces.iter().filter(|(_, fs)| set.iter().all(|f| fs.contains(f))).map(|(&e, _)| e).collect();
            Some(if es.is_empty() { face_sel() } else { Selection::edges(es) })
        } else {
            let vs: Vec<[f64; 3]> = vertex_faces
                .iter()
                .filter(|(_, fs)| set.iter().all(|f| fs.contains(f)))
                .map(|(&v, _)| brep.vertex(v).point.to_array())
                .collect();
            if vs.is_empty() {
                Some(face_sel())
            } else {
                targets.push(Target::Vertices(vs));
                None
            }
        };
        if let Some(sel) = sel {
            targets.push(Target::Near(Nearest::of(brep, &sel).map_err(cad_err)?));
        }
    }
    let mut out = Vec::with_capacity(3 * p.nrows());
    for (i, row) in p.rows().into_iter().enumerate() {
        let q = [row[0], row[1], row[2]];
        let k = g[i];
        let r = if k < 0 {
            q
        } else {
            match targets.get(k as usize).ok_or_else(|| invalid("a group out of range"))? {
                Target::Near(n) => n.to(v3(q)).map_err(cad_err)?.on_b.to_array(),
                Target::Vertices(vs) => *vs
                    .iter()
                    .min_by(|a, b| {
                        let d = |x: &[f64; 3]| (0..3).map(|j| (x[j] - q[j]).powi(2)).sum::<f64>();
                        d(a).total_cmp(&d(b))
                    })
                    .expect("vertices"),
            }
        };
        out.extend(r);
    }
    Ok(to2d(py, p.nrows(), 3, out))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cad_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(cad_project, m)?)?;
    m.add("CadError", m.py().get_type::<CadError>())?;
    m.add_class::<PyBrep>()?;
    m.add_function(wrap_pyfunction!(springrep_version, m)?)?;
    m.add_function(wrap_pyfunction!(cad_extrude, m)?)?;
    m.add_function(wrap_pyfunction!(cad_revolve, m)?)?;
    m.add_function(wrap_pyfunction!(cad_loft, m)?)?;
    m.add_function(wrap_pyfunction!(cad_primitive, m)?)?;
    m.add_function(wrap_pyfunction!(cad_boolean, m)?)?;
    m.add_function(wrap_pyfunction!(cad_union_all, m)?)?;
    m.add_function(wrap_pyfunction!(cad_difference_all, m)?)?;
    m.add_function(wrap_pyfunction!(cad_fillet, m)?)?;
    m.add_function(wrap_pyfunction!(cad_chamfer, m)?)?;
    m.add_function(wrap_pyfunction!(cad_shell, m)?)?;
    m.add_function(wrap_pyfunction!(cad_offset, m)?)?;
    m.add_function(wrap_pyfunction!(cad_draft, m)?)?;
    m.add_function(wrap_pyfunction!(cad_imprint, m)?)?;
    m.add_function(wrap_pyfunction!(cad_read_step, m)?)?;
    Ok(())
}
