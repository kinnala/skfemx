//! Bindings of the `delmesh` crate: regular (weighted Delaunay)
//! triangulations, for tests and benchmarks of the mesher's core.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use delmesh::{Inserted, State, Triangulation};

/// The regular triangulation of `points` (n, 3) with `weights` (n,), zero
/// by default, inside an enclosing tetrahedron. Returns the cells (m, 4) as
/// point indices, the enclosing tetrahedron's four corners numbered
/// n … n+3, those corners (4, 3), and for each point whether it is a vertex
/// (1), hidden (0) or a duplicate (-1).
#[pyfunction]
#[pyo3(signature = (points, weights=None))]
#[allow(clippy::type_complexity)]
pub fn regular_triangulation<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i8>>)> {
    let a = points.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err("points must have shape (n, 3)"));
    }
    let pts: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let n = pts.len();
    let w: Option<Vec<f64>> = weights.map(|w| w.as_array().to_vec());
    if w.as_ref().is_some_and(|w| w.len() != n) {
        return Err(PyValueError::new_err("one weight per point"));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if n == 0 {
        lo = [0.0; 3];
        hi = [1.0; 3];
    }
    let mut t = Triangulation::new(lo, hi);
    let res = t.insert_all(&pts, w.as_deref()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    // internal index -> output index: points first, the corners after them
    let mut out_index = vec![-1i64; t.nvertices()];
    for (i, r) in res.iter().enumerate() {
        match *r {
            Inserted::Vertex(v) | Inserted::Hidden(v) => out_index[v as usize] = i as i64,
            Inserted::Duplicate(_) => {}
        }
    }
    for (k, o) in out_index.iter_mut().take(4).enumerate() {
        *o = (n + k) as i64;
    }
    let state: Vec<i8> = res
        .iter()
        .map(|r| match *r {
            Inserted::Vertex(v) | Inserted::Hidden(v) => (t.state[v as usize] == State::Vertex) as i8,
            Inserted::Duplicate(_) => -1,
        })
        .collect();
    let cells: Vec<i64> = t.cell_ids().flat_map(|c| t.cells[c as usize].map(|v| out_index[v as usize])).collect();
    let m = cells.len() / 4;
    let corners: Vec<f64> = t.points[..4].iter().flatten().copied().collect();
    Ok((
        Array2::from_shape_vec((m, 4), cells).unwrap().into_pyarray(py),
        Array2::from_shape_vec((4, 3), corners).unwrap().into_pyarray(py),
        state.into_pyarray(py),
    ))
}
