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
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyTuple};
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

/// Springrep arenas as the mesher sees them: one solid, or the parts of an
/// imprinted assembly. A point is in subdomain `1 + i` when part `i` holds
/// it. The boundary patches are the faces of all parts, numbered part after
/// part (global face `off[i] + j` is face `j` of part `i`): faces join across
/// smooth edges between faces of the same names and the same contacts, and
/// the two faces of a contact are one patch, the interface.
struct CadDomain<'a> {
    parts: Vec<CadPart<'a>>,
    /// Each global face's (part, face).
    face_ids: Vec<(usize, FaceId)>,
    lo: [f64; 3],
    hi: [f64; 3],
    face_patch: Vec<u32>,
    patch_faces: Vec<Vec<usize>>,
    curves: Vec<CadCurve>,
    corners: Vec<delmesh::domain::Corner>,
    /// Per part, `Nearest` over the faces of all patches but some, by the patches left out.
    nearest: std::cell::RefCell<BTreeMap<Vec<u32>, Vec<Option<springrep::distance::Nearest<'a>>>>>,
}

struct CadPart<'a> {
    b: &'a Brep,
    rays: Rays<'a>,
    /// The global number of each face.
    index: BTreeMap<FaceId, usize>,
}

struct CadCurve {
    part: usize,
    edge: springrep::topo::EdgeId,
    /// (parameter, arc length) samples, increasing.
    table: Vec<(f64, f64)>,
    info: delmesh::domain::FeatureCurve,
    /// The global faces along it, in every part.
    faces: Vec<usize>,
}

fn find(p: &mut [usize], x: usize) -> usize {
    let mut r = x;
    while p[r] != r {
        r = p[r];
    }
    let mut y = x;
    while p[y] != r {
        let n = p[y];
        p[y] = r;
        y = n;
    }
    r
}

fn unite(p: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(p, a), find(p, b));
    if a != b {
        p[a.max(b)] = a.min(b);
    }
}

impl<'a> CadDomain<'a> {
    /// `contacts`: (part a, face a, part b, face b), faces numbered within their part.
    fn new(parts: &[&'a Brep], contacts: &[(usize, usize, usize, usize)]) -> PyResult<CadDomain<'a>> {
        use springrep::topo::{EdgeId, VertexId};
        let mut cparts = Vec::new();
        let mut face_ids = Vec::new();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (i, &b) in parts.iter().enumerate() {
            let rays = Rays::new(b).map_err(cad_err)?;
            let bb = measure::bbox(b);
            for k in 0..3 {
                lo[k] = lo[k].min(bb.min.to_array()[k]);
                hi[k] = hi[k].max(bb.max.to_array()[k]);
            }
            let mut index = BTreeMap::new();
            for f in b.face_ids() {
                index.insert(f, face_ids.len());
                face_ids.push((i, f));
            }
            cparts.push(CadPart { b, rays, index });
        }
        let nf = face_ids.len();
        let size = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt().max(1e-300);
        let global = |p: usize, j: usize| -> PyResult<usize> {
            parts.get(p).and_then(|b| b.face_ids().nth(j)).map(|f| cparts[p].index[&f]).ok_or_else(|| invalid("contact face out of range"))
        };
        // the parts each face touches, and the interfaces
        let mut partners: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); nf];
        let mut parent: Vec<usize> = (0..nf).collect();
        for &(pa, fa, pb, fb) in contacts {
            let (ga, gb) = (global(pa, fa)?, global(pb, fb)?);
            partners[ga].insert(pb);
            partners[gb].insert(pa);
            unite(&mut parent, ga, gb);
        }
        // edges between faces of one part: joined, or candidate features
        let mut candidates: Vec<(usize, EdgeId, Vec<usize>)> = Vec::new();
        for (pi, part) in cparts.iter().enumerate() {
            let b = part.b;
            for e in b.edge_ids() {
                let ed = b.edge(e);
                if ed.is_degenerate() {
                    continue;
                }
                let mut fs: Vec<usize> =
                    b.edge_uses(e).iter().filter_map(|&c| part.index.get(&b.coedge_face(c)).copied()).collect();
                fs.sort_unstable();
                fs.dedup();
                if fs.len() < 2 {
                    continue; // a seam
                }
                let curve = ed.curve.as_ref().expect("not degenerate");
                let face = |g: usize| b.face(face_ids[g].1);
                let same = fs.windows(2).all(|w| face(w[0]).names == face(w[1]).names && partners[w[0]] == partners[w[1]]);
                let smooth = fs.len() == 2
                    && [0.25, 0.5, 0.75].iter().all(|&u| {
                        let t = ed.range.0 + u * (ed.range.1 - ed.range.0);
                        measure::normal_at(b, curve.eval(t), 1e-6 * size).is_some()
                    });
                if same && smooth {
                    unite(&mut parent, fs[0], fs[1]);
                } else {
                    candidates.push((pi, e, fs));
                }
            }
        }
        let mut patch_of_root = BTreeMap::new();
        let mut face_patch = vec![0u32; nf];
        let mut patch_faces: Vec<Vec<usize>> = Vec::new();
        for f in 0..nf {
            let r = find(&mut parent, f);
            let p = *patch_of_root.entry(r).or_insert_with(|| {
                patch_faces.push(Vec::new());
                patch_faces.len() - 1
            });
            face_patch[f] = p as u32;
            patch_faces[p].push(f);
        }
        // vertices that coincide across parts are one; so are edges with the
        // same ends that pass through the same middle
        let tol = 1e-7 * size;
        let mut verts: Vec<(usize, VertexId, Point3)> = Vec::new();
        let mut vert_index: BTreeMap<(usize, VertexId), usize> = BTreeMap::new();
        for (pi, e, _) in &candidates {
            let ed = cparts[*pi].b.edge(*e);
            for v in [ed.start, ed.end] {
                vert_index.entry((*pi, v)).or_insert_with(|| {
                    verts.push((*pi, v, cparts[*pi].b.vertex(v).point));
                    verts.len() - 1
                });
            }
        }
        let mut vparent: Vec<usize> = (0..verts.len()).collect();
        for i in 0..verts.len() {
            for j in i + 1..verts.len() {
                if verts[i].0 != verts[j].0 && (verts[i].2 - verts[j].2).norm() < tol {
                    unite(&mut vparent, i, j);
                }
            }
        }
        let ends: Vec<[usize; 2]> = candidates
            .iter()
            .map(|(pi, e, _)| {
                let ed = cparts[*pi].b.edge(*e);
                let mut k = [vert_index[&(*pi, ed.start)], vert_index[&(*pi, ed.end)]].map(|v| find(&mut vparent, v));
                k.sort_unstable();
                k
            })
            .collect();
        let mids: Vec<Point3> = candidates
            .iter()
            .map(|(pi, e, _)| {
                let ed = cparts[*pi].b.edge(*e);
                ed.curve.as_ref().expect("not degenerate").eval(0.5 * (ed.range.0 + ed.range.1))
            })
            .collect();
        let mut eparent: Vec<usize> = (0..candidates.len()).collect();
        let mut by_ends: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
        for (i, k) in ends.iter().enumerate() {
            by_ends.entry(*k).or_default().push(i);
        }
        for group in by_ends.values() {
            for (x, &i) in group.iter().enumerate() {
                for &j in &group[x + 1..] {
                    if candidates[i].0 != candidates[j].0 && (mids[i] - mids[j]).norm() < tol * 10.0 {
                        unite(&mut eparent, i, j);
                    }
                }
            }
        }
        let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in 0..candidates.len() {
            classes.entry(find(&mut eparent, i)).or_default().push(i);
        }
        // a curve where two patches or more meet, and its end corners
        let mut corner_of: BTreeMap<usize, u32> = BTreeMap::new();
        let mut corners: Vec<delmesh::domain::Corner> = Vec::new();
        let mut curves = Vec::new();
        for members in classes.values() {
            let mut faces: Vec<usize> = members.iter().flat_map(|&i| candidates[i].2.iter().copied()).collect();
            faces.sort_unstable();
            faces.dedup();
            let mut patches: Vec<u32> = faces.iter().map(|&f| face_patch[f]).collect();
            patches.sort_unstable();
            patches.dedup();
            if patches.len() < 2 {
                continue; // between faces of one patch (e.g. a crease within same-named faces): kept as one patch
            }
            let (pi, e, _) = &candidates[members[0]];
            let b = cparts[*pi].b;
            let ed = b.edge(*e);
            let curve = ed.curve.as_ref().expect("not degenerate");
            let n = 256;
            let mut table = Vec::with_capacity(n + 1);
            let mut s = 0.0;
            let mut prev = curve.eval(ed.range.0);
            for i in 0..=n {
                let t = ed.range.0 + (ed.range.1 - ed.range.0) * i as f64 / n as f64;
                let p = curve.eval(t);
                s += (p - prev).norm();
                prev = p;
                table.push((t, s));
            }
            let mut corner = |v: VertexId| -> u32 {
                let class = find(&mut vparent, vert_index[&(*pi, v)]);
                *corner_of.entry(class).or_insert_with(|| {
                    corners.push(delmesh::domain::Corner { point: b.vertex(v).point.to_array(), patches: vec![] });
                    (corners.len() - 1) as u32
                })
            };
            let (start, end) = (corner(ed.start), corner(ed.end));
            for c in [start, end] {
                let cp = &mut corners[c as usize].patches;
                cp.extend(&patches);
                cp.sort_unstable();
                cp.dedup();
            }
            curves.push(CadCurve {
                part: *pi,
                edge: *e,
                info: delmesh::domain::FeatureCurve {
                    start: Some(start),
                    end: Some(end),
                    closed: start == end,
                    length: table.last().map_or(0.0, |x| x.1),
                    patches,
                },
                table,
                faces,
            });
        }
        Ok(CadDomain {
            parts: cparts,
            face_ids,
            lo,
            hi,
            face_patch,
            patch_faces,
            curves,
            corners,
            nearest: std::cell::RefCell::new(BTreeMap::new()),
        })
    }

    fn size(&self) -> f64 {
        (0..3).map(|k| (self.hi[k] - self.lo[k]).powi(2)).sum::<f64>().sqrt()
    }
}

impl delmesh::domain::Domain for CadDomain<'_> {
    fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        (self.lo, self.hi)
    }

    fn label(&self, p: &[f64; 3]) -> u32 {
        // the first part holding p; on the boundary of two parts (an
        // interface), the first of them
        let mut on = None;
        for (i, part) in self.parts.iter().enumerate() {
            match part.rays.holds(v3(*p)) {
                Some(true) => return i as u32 + 1,
                None => {
                    if let Some(j) = on {
                        return j;
                    }
                    on = Some(i as u32 + 1);
                }
                Some(false) => {}
            }
        }
        0
    }

    fn first_crossing(&self, a: &[f64; 3], b: &[f64; 3]) -> Option<([f64; 3], u32)> {
        let d = Vec3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
        let len = d.norm();
        if !(len > 0.0) || !len.is_finite() {
            return None;
        }
        let mut best: Option<(f64, [f64; 3], u32)> = None;
        for part in &self.parts {
            let Ok(hits) = part.rays.cast(v3(*a), d, (0.0, len)) else { continue };
            let Some(h) = hits.first() else { continue };
            let Some(&g) = part.index.get(&h.face) else { continue };
            if best.is_none_or(|x| h.t < x.0) {
                best = Some((h.t, h.point.to_array(), self.face_patch[g]));
            }
        }
        best.map(|x| (x.1, x.2))
    }

    fn patch_near(&self, p: &[f64; 3]) -> u32 {
        let mut best: Option<(f64, usize)> = None;
        for part in &self.parts {
            if let Some((f, d)) = measure::face_at(part.b, v3(*p)) {
                if let Some(&g) = part.index.get(&f) {
                    if best.is_none_or(|x| d < x.0) {
                        best = Some((d, g));
                    }
                }
            }
        }
        self.face_patch[best.map_or(0, |x| x.1)]
    }

    fn corners(&self) -> Vec<delmesh::domain::Corner> {
        self.corners.clone()
    }

    fn curves(&self) -> Vec<delmesh::domain::FeatureCurve> {
        self.curves.iter().map(|c| c.info.clone()).collect()
    }

    fn curve_point(&self, c: u32, f: f64) -> [f64; 3] {
        let cv = &self.curves[c as usize];
        let target = f.clamp(0.0, 1.0) * cv.info.length;
        let j = cv.table.partition_point(|x| x.1 < target).clamp(1, cv.table.len() - 1);
        let ((t0, s0), (t1, s1)) = (cv.table[j - 1], cv.table[j]);
        let t = if s1 > s0 { t0 + (target - s0) / (s1 - s0) * (t1 - t0) } else { t0 };
        let ed = self.parts[cv.part].b.edge(cv.edge);
        let t = if f <= 0.0 { ed.range.0 } else if f >= 1.0 { ed.range.1 } else { t };
        ed.curve.as_ref().expect("not degenerate").eval(t).to_array()
    }

    fn project(&self, p: &[f64; 3], patch: u32) -> Option<[f64; 3]> {
        // onto the patch's untrimmed surfaces, the nearest: a smoothed vertex
        // cannot leave its face, since crossing the edge of its fan of boundary
        // triangles would invert a tetrahedron, which the optimisation refuses
        let q = v3(*p);
        let mut best: Option<(f64, [f64; 3])> = None;
        for &g in &self.patch_faces[patch as usize] {
            let (pi, f) = self.face_ids[g];
            let s = &self.parts[pi].b.face(f).surface;
            let uv = s.project(q);
            let x = s.eval(uv.x, uv.y);
            let d = (x - q).norm();
            if d.is_finite() && best.is_none_or(|b| d < b.0) {
                best = Some((d, x.to_array()));
            }
        }
        best.map(|b| b.1)
    }

    fn distance_to_patches(&self, p: &[f64; 3], exclude: &[u32]) -> f64 {
        let mut key: Vec<u32> = exclude.to_vec();
        key.sort_unstable();
        key.dedup();
        let mut cache = self.nearest.borrow_mut();
        let near = cache.entry(key.clone()).or_insert_with(|| {
            self.parts
                .iter()
                .map(|part| {
                    let faces: Vec<FaceId> =
                        part.index.iter().filter(|(_, g)| !key.contains(&self.face_patch[**g])).map(|(f, _)| *f).collect();
                    if faces.is_empty() {
                        return None;
                    }
                    springrep::distance::Nearest::of(part.b, &springrep::distance::Selection::faces(faces)).ok()
                })
                .collect()
        });
        near.iter()
            .filter_map(|n| n.as_ref().and_then(|n| n.to(v3(*p)).ok()))
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min)
    }

    fn seeds(&self, spacing: f64) -> Vec<([f64; 3], u32)> {
        let size = self.size();
        let lin = (spacing * 0.05).clamp(1e-4 * size, 1e-2 * size);
        let mut out = Vec::new();
        for part in &self.parts {
            let Ok(m) = mesh::tessellate(part.b, &MeshOptions::within(lin)) else { continue };
            // inside every face: a short ray through each triangle's centroid, along its
            // normal, meets the face (a flat face's triangles have no vertex inside it)
            for (f, range) in &m.faces {
                let Some(&g) = part.index.get(f) else { continue };
                let patch = self.face_patch[g];
                for t in &m.triangles[range.clone()] {
                    let p = t.map(|v| m.positions[v as usize]);
                    let c = (p[0] + p[1] + p[2]) * (1.0 / 3.0);
                    let n = (p[1] - p[0]).cross(p[2] - p[0]);
                    let Some(nu) = n.unit() else { continue };
                    let reach = 4.0 * lin + 1e-6 * size;
                    let Ok(hits) = part.rays.cast(c - nu * reach, nu, (0.0, 2.0 * reach)) else { continue };
                    if let Some(h) =
                        hits.iter().filter(|h| h.face == *f).min_by(|a, b| (a.t - reach).abs().total_cmp(&(b.t - reach).abs()))
                    {
                        out.push((h.point.to_array(), patch));
                    }
                }
                // and the vertices, for curved faces
                for t in &m.triangles[range.clone()] {
                    for &v in t {
                        out.push((m.positions[v as usize].to_array(), patch));
                    }
                }
            }
        }
        delmesh::domain::thin(out, spacing)
    }
}

/// A tetrahedral mesh of the solid, or of the imprinted parts with their
/// `contacts` (part a, face a, part b, face b), by Delaunay refinement
/// (`delmesh`): `points` (n, 3), `tets` (m, 4) with their part `tet_labels`
/// (1 + part index), boundary and interface `faces` (k, 3) with their patch
/// `face_patch` and the labels on either side `face_labels` (0 outside),
/// `point_patch` (-1 off the boundary) and `stats`. Faces are numbered
/// globally, part after part: `face_part` and `face_local` give each one's
/// part and number in it.
///
/// Sizes: the smallest of `h`, the `grid` (lo, step, dims, values in x-fastest
/// order) and the `background` mesh (points, tets, vertex values; graded with
/// `gradation` when given).
#[pyfunction]
#[pyo3(signature = (parts, contacts, h, facet_angle=25.0, facet_distance=None, radius_edge=2.0, max_vertices=2_000_000,
                    grid=None, background=None, gradation=None, optimize=30.0, progress=None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cad_mesh<'py>(
    py: Python<'py>,
    parts: Vec<PyRef<'_, PyBrep>>,
    contacts: Vec<(usize, usize, usize, usize)>,
    h: f64,
    facet_angle: f64,
    facet_distance: Option<f64>,
    radius_edge: f64,
    max_vertices: usize,
    grid: Option<([f64; 3], [f64; 3], [usize; 3], PyReadonlyArray1<'py, f64>)>,
    background: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>, PyReadonlyArray1<'py, f64>)>,
    gradation: Option<f64>,
    optimize: f64,
    progress: Option<Bound<'py, PyAny>>,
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
        optimize,
        optimize_passes: 8,
    };
    if parts.is_empty() {
        return Err(invalid("nothing to mesh"));
    }
    let breps: Vec<&Brep> = parts.iter().map(|p| &*p.b).collect();
    let dom = CadDomain::new(&breps, &contacts)?;
    // Python's signals are checked now and then (Ctrl-C; in Pyodide, the
    // interrupt buffer), and `progress(stage, vertices)` is called
    let mut failure: Option<PyErr> = None;
    let mut poll = |stage: delmesh::refine::Stage, n: usize| -> bool {
        if let Err(e) = py.check_signals() {
            failure = Some(e);
            return false;
        }
        if let Some(cb) = &progress {
            if let Err(e) = cb.call1((stage.name(), n)) {
                failure = Some(e);
                return false;
            }
        }
        true
    };
    let m = match delmesh::refine::mesh_with(&dom, &size, &crit, &mut poll) {
        Ok(m) => m,
        Err(delmesh::refine::MeshError::Cancelled) => {
            return Err(failure.take().unwrap_or_else(|| CadError::new_err("meshing: cancelled")));
        }
        Err(e) => return Err(CadError::new_err(format!("meshing: {e}"))),
    };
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
    // patches are faces joined across smooth edges between faces of the same names
    d.set_item("tet_labels", m.tet_labels.iter().map(|&l| l as i64).collect::<Vec<_>>().into_pyarray(py))?;
    let fl: Vec<i64> = m.face_labels.iter().flat_map(|l| l.map(i64::from)).collect();
    d.set_item("face_labels", to2d(py, m.face_labels.len(), 2, fl))?;
    d.set_item("face_part", dom.face_ids.iter().map(|x| x.0).collect::<Vec<_>>())?;
    // global face number to the face's number within its part
    let mut local = Vec::with_capacity(dom.face_ids.len());
    for (i, part) in dom.parts.iter().enumerate() {
        local.extend((0..part.index.len()).map(|j| (i, j)));
    }
    d.set_item("face_local", local.iter().map(|x| x.1).collect::<Vec<_>>())?;
    d.set_item("patch_faces", dom.patch_faces.clone())?;
    d.set_item("curve_faces", dom.curves.iter().map(|c| c.faces.clone()).collect::<Vec<_>>())?;
    let ce: Vec<i64> = m.curve_edges.iter().flat_map(|(e, _)| e.map(i64::from)).collect();
    d.set_item("curve_edges", to2d(py, m.curve_edges.len(), 2, ce))?;
    d.set_item("curve_of_edge", m.curve_edges.iter().map(|(_, c)| *c as i64).collect::<Vec<_>>().into_pyarray(py))?;
    let st = PyDict::new(py);
    st.set_item("surface_points", m.stats.surface_points)?;
    st.set_item("volume_points", m.stats.volume_points)?;
    st.set_item("encroachments", m.stats.encroachments)?;
    st.set_item("manifold_rounds", m.stats.manifold_rounds)?;
    st.set_item("non_manifold", m.stats.non_manifold)?;
    st.set_item("facet_reasons", m.stats.facet_reasons.to_vec())?;
    st.set_item("cell_reasons", m.stats.cell_reasons.to_vec())?;
    st.set_item("balls", m.stats.balls)?;
    st.set_item("in_ball", m.stats.in_ball)?;
    st.set_item("near_vertex", m.stats.near_vertex)?;
    st.set_item("bad_topology", m.stats.bad_topology)?;
    st.set_item("protection_scale", m.stats.protection_scale)?;
    st.set_item("attempts", m.stats.attempts)?;
    let sec = m.stats.seconds;
    st.set_item("seconds", [("protect", sec[0]), ("refine", sec[1]), ("optimize", sec[2])].into_py_dict(py)?)?;
    let o = &m.stats.optimized;
    st.set_item("dihedral_before", o.before.to_vec())?;
    st.set_item("dihedral", if optimize > 0.0 { o.after.to_vec() } else { o.before.to_vec() })?;
    st.set_item("flips", o.flips23)?;
    st.set_item("edge_removals", o.edge_removals)?;
    st.set_item("smoothed", o.smoothed)?;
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
