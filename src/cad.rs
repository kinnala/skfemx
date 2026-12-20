//! Programmable CAD on the vendored springrep kernel (Cargo feature `cad`).
//!
//! For now this module only proves that the kernel is linked and works in
//! every build, CPython and Pyodide alike: `cad_smoke` runs a boolean, a
//! fillet, point classification and tessellation. The Python API
//! (`skfemx.cad`) is built on top of it.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use springrep::{
    blend::fillet,
    boolean::difference,
    math::{Frame, Point3, Vec2, Vec3},
    measure,
    mesh::{tessellate, MeshOptions},
    profile::Profile,
    rays::Rays,
    sweep::extrude,
};

fn cad_err(e: springrep::Error) -> PyErr {
    PyValueError::new_err(format!("springrep: {e}"))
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

/// A plate (60 x 40 x 8) with a bore of diameter 12 through it, the bore's rim
/// on the top face rounded with radius 1.5, the example of springrep's README.
/// Returns its volume and area, the names of its faces, whether each of
/// `points` lies inside, and a tessellation within `linear` (positions,
/// triangles and each triangle's face).
#[pyfunction]
#[pyo3(signature = (points, linear=0.05))]
pub fn cad_smoke<'py>(py: Python<'py>, points: Vec<[f64; 3]>, linear: f64) -> PyResult<Bound<'py, PyDict>> {
    let base = Frame::new(Vec3::ZERO, Vec3::Z, Vec3::X).map_err(cad_err)?;
    let below = Frame::new(Vec3::new(0.0, 0.0, -1.0), Vec3::Z, Vec3::X).map_err(cad_err)?;
    let plate = extrude(&Profile::rect(Vec2::ZERO, 60.0, 40.0), &base, 8.0, "plate").map_err(cad_err)?;
    let bore = extrude(&Profile::circle(Vec2::ZERO, 12.0), &below, 10.0, "bore").map_err(cad_err)?;
    let part = difference(&plate, &bore).map_err(cad_err)?;
    let part = fillet(&part, &[("plate.end", "bore.side")], 1.5, "round").map_err(cad_err)?;

    let rays = Rays::new(&part).map_err(cad_err)?;
    let inside: Vec<i64> = points
        .iter()
        .map(|p| match rays.holds(Point3::new(p[0], p[1], p[2])) {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        })
        .collect();

    let faces: Vec<_> = part.face_ids().collect();
    let names: Vec<Vec<String>> = faces
        .iter()
        .map(|&f| part.face(f).names.iter().map(ToString::to_string).collect())
        .collect();

    let mesh = tessellate(&part, &MeshOptions::within(linear)).map_err(cad_err)?;
    let xyz: Vec<f64> = mesh.positions.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let tri: Vec<i64> = mesh.triangles.iter().flat_map(|t| t.map(i64::from)).collect();
    let mut face_of = vec![-1i64; mesh.triangles.len()];
    for (f, range) in &mesh.faces {
        let k = faces.iter().position(|g| g == f).map_or(-1, |k| k as i64);
        face_of[range.clone()].fill(k);
    }

    let d = PyDict::new(py);
    d.set_item("volume", measure::volume(&part))?;
    d.set_item("area", measure::area(&part))?;
    d.set_item("names", names)?;
    d.set_item("inside", inside.into_pyarray(py))?;
    let np = mesh.positions.len();
    let nt = mesh.triangles.len();
    let positions: Bound<'py, PyArray2<f64>> = Array2::from_shape_vec((np, 3), xyz).unwrap().into_pyarray(py);
    let triangles: Bound<'py, PyArray2<i64>> = Array2::from_shape_vec((nt, 3), tri).unwrap().into_pyarray(py);
    let face_of: Bound<'py, PyArray1<i64>> = face_of.into_pyarray(py);
    d.set_item("positions", positions)?;
    d.set_item("triangles", triangles)?;
    d.set_item("face", face_of)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(springrep_version, m)?)?;
    m.add_function(wrap_pyfunction!(cad_smoke, m)?)?;
    Ok(())
}
