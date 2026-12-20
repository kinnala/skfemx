//! skfemx core: PyO3 bindings.

pub mod adaptive;
pub mod assemble;
#[cfg(feature = "cad")]
pub mod cad;
pub mod delaunay;
pub mod direct;
pub mod eigen;
pub mod element;
pub mod elemdef;
pub mod form;
pub mod geometry;
pub mod ilu;
pub mod io;
pub mod iterative;
pub mod mesh;
pub mod model_kernels;
pub mod numbering;
pub mod partition;
pub mod polyset;
pub mod probe;
pub mod quadrature;
pub mod sample;
pub mod refcell;
pub mod sparse;
pub mod vecdef;

use assemble::{assemble_with, Assembled, Basis, Field, QArg};
use element::Element;
use form::{compile, compile_nonlinear, CompiledForm, FormKind, TNode};
use mesh::{Dofs, Mesh};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use refcell::CellType;
use sparse::Csr;
use std::collections::BTreeMap;
use std::sync::Arc;

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn to2d<'py, T: numpy::Element>(py: Python<'py>, rows: usize, cols: usize, v: Vec<T>) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((rows, cols), v).unwrap().into_pyarray(py)
}

/// Transpose a row-major (n x k) buffer into a (k x n) array (skfem layout).
fn to2d_t<'py, T: numpy::Element + Copy + Default>(py: Python<'py>, n: usize, k: usize, v: &[T]) -> Bound<'py, PyArray2<T>> {
    let mut out = vec![T::default(); n * k];
    for i in 0..n {
        for j in 0..k {
            out[j * n + i] = v[i * k + j];
        }
    }
    to2d(py, k, n, out)
}

fn tag_dict<'py>(py: Python<'py>, t: &BTreeMap<String, Vec<usize>>) -> BTreeMap<String, Bound<'py, PyArray1<i64>>> {
    t.iter().map(|(k, v)| (k.clone(), v.iter().map(|&x| x as i64).collect::<Vec<_>>().into_pyarray(py))).collect()
}

#[pyclass(name = "Mesh", module = "skfemx._core", frozen)]
struct PyMesh {
    inner: Arc<Mesh>,
}

#[pymethods]
impl PyMesh {
    /// Mesh(kind, p, t, doflocs=None): p of shape (gdim, nverts) with
    /// tdim <= gdim <= 3 and t of shape (nvc, nelems); `doflocs` (gdim,
    /// nnodes) makes a quadratic mesh, its nodes numbered like the P2/Q2
    /// DOFs. With t listing all P2/Q2 nodes of each element (local DOF order)
    /// and no `doflocs`, p holds all nodes (external formats).
    #[new]
    #[pyo3(signature = (kind, p, t, doflocs=None))]
    fn new(kind: &str, p: PyReadonlyArray2<f64>, t: PyReadonlyArray2<i64>, doflocs: Option<PyReadonlyArray2<f64>>) -> PyResult<Self> {
        let cell = CellType::from_str(kind).ok_or_else(|| err(format!("unknown cell type '{kind}'")))?;
        let p = p.as_array();
        let t = t.as_array();
        let gdim = p.shape()[0];
        if gdim < cell.dim() || gdim > 3 {
            return Err(err(format!("p must have shape (d, N) with {} <= d <= 3", cell.dim())));
        }
        let nloc = Element::parse(Mesh::quadratic_spec(cell)).map_err(err)?.nbfun();
        let full = t.shape()[0] == nloc && t.shape()[0] != cell.nverts() && doflocs.is_none();
        if t.shape()[0] != cell.nverts() && !full {
            return Err(err(format!("expected t of shape ({}, M)", cell.nverts())));
        }
        let pv: Vec<f64> = (0..p.shape()[1]).flat_map(|v| (0..p.shape()[0]).map(move |d| (v, d))).map(|(v, d)| p[[d, v]]).collect();
        let mut tv = Vec::with_capacity(t.len());
        for e in 0..t.shape()[1] {
            for i in 0..t.shape()[0] {
                let x = t[[i, e]];
                if x < 0 {
                    return Err(err("negative vertex index".into()));
                }
                tv.push(x as usize);
            }
        }
        if full {
            return Ok(PyMesh { inner: Arc::new(Mesh::from_nodes(cell, gdim, &pv, &tv).map_err(err)?) });
        }
        let mut m = Mesh::new(cell, gdim, pv, tv).map_err(err)?;
        if let Some(d) = doflocs {
            let d = d.as_array();
            if d.shape()[0] != gdim {
                return Err(err("doflocs must have as many rows as p".into()));
            }
            let dv: Vec<f64> = (0..d.shape()[1]).flat_map(|v| (0..gdim).map(move |k| (v, k))).map(|(v, k)| d[[k, v]]).collect();
            m = m.with_quadratic(dv).map_err(err)?;
        }
        Ok(PyMesh { inner: Arc::new(m) })
    }

    /// Uniformly refined `n` times; quadratic meshes through their linear
    /// mesh (straight new nodes) unless `curved`. Tags are carried over,
    /// except the kinds skipped.
    #[pyo3(signature = (n, curved=false, skip_boundaries=false, skip_subdomains=false, skip_paths=false))]
    fn refined(&self, py: Python<'_>, n: usize, curved: bool, skip_boundaries: bool, skip_subdomains: bool, skip_paths: bool) -> PyMesh {
        let inner = py.detach(|| {
            let mut m = stripped(&self.inner, [skip_boundaries, skip_subdomains, skip_paths]);
            for _ in 0..n {
                m = Arc::new(m.refined_with(curved));
            }
            m
        });
        PyMesh { inner }
    }

    /// Adaptive refinement of the marked elements (line, triangle and
    /// tetrahedral meshes), as scikit-fem's; tags are carried over.
    #[pyo3(signature = (marked, curved=false, skip_boundaries=false, skip_subdomains=false, skip_paths=false))]
    fn refined_adaptive(&self, py: Python<'_>, marked: Vec<usize>, curved: bool, skip_boundaries: bool, skip_subdomains: bool, skip_paths: bool) -> PyResult<PyMesh> {
        let m = stripped(&self.inner, [skip_boundaries, skip_subdomains, skip_paths]);
        let out = py.detach(move || m.refined_adaptive(&marked, curved)).map_err(err)?;
        Ok(PyMesh { inner: Arc::new(out) })
    }

    /// The quadratic mesh with straight sides (scikit-fem's `from_mesh`).
    fn to_quadratic(&self, py: Python<'_>) -> PyMesh {
        let m = Arc::clone(&self.inner);
        PyMesh { inner: Arc::new(py.detach(move || m.to_quadratic())) }
    }

    /// The same mesh (topology, orientations and tags shared) with other
    /// coordinates, (gdim, nnodes): the vertices of linear meshes, all P2/Q2
    /// nodes of quadratic ones (numbered as `doflocs()`).
    fn with_coordinates(&self, py: Python<'_>, coords: PyReadonlyArray2<f64>) -> PyResult<PyMesh> {
        let d = coords.as_array();
        let g = self.inner.gdim;
        if d.shape()[0] != g {
            return Err(err(format!("coordinates must have shape ({g}, N)")));
        }
        let dv: Vec<f64> = (0..d.shape()[1]).flat_map(|v| (0..g).map(move |k| (v, k))).map(|(v, k)| d[[k, v]]).collect();
        let m = Arc::clone(&self.inner);
        Ok(PyMesh { inner: Arc::new(py.detach(move || m.with_coordinates(dv)).map_err(err)?) })
    }

    /// The linear mesh (vertices and topology, without the curved geometry).
    fn linear(&self) -> PyMesh {
        PyMesh { inner: Arc::new(self.inner.linear()) }
    }

    /// Nodes of the geometry element: (gdim, nnodes) coordinates, the
    /// vertices for linear meshes.
    fn doflocs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let g = self.inner.geometry();
        to2d_t(py, g.coords.len() / self.inner.gdim, self.inner.gdim, g.coords)
    }
    /// Geometry nodes of each element in the local DOF order, (nloc, nelems).
    fn geometry_nodes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let (_, conn, nn) = self.inner.nodes_and_connectivity();
        let t: Vec<i64> = conn.iter().map(|&x| x as i64).collect();
        to2d_t(py, self.inner.nelems(), nn, &t)
    }
    /// Orientation codes of the element edges (3D), (nedges per cell, nelems);
    /// see `Orientations` in `src/mesh.rs`.
    fn t2e_orient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        let o = self.inner.orientations();
        to2d_t(py, self.inner.nelems(), self.inner.cell.nedges(), &o.t2e)
    }
    /// Orientation codes of the element facets, (nfacets per cell, nelems).
    fn t2f_orient<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        let o = self.inner.orientations();
        to2d_t(py, self.inner.nelems(), self.inner.cell.nfacets(), &o.t2f)
    }

    /// Copy with tags added or replaced: dicts of index lists (paths: edge
    /// indices of 3D meshes, with optional 0/1 directions).
    #[pyo3(signature = (boundaries=None, subdomains=None, orientations=None, paths=None, path_orientations=None))]
    fn with_tags(
        &self,
        boundaries: Option<BTreeMap<String, Vec<usize>>>,
        subdomains: Option<BTreeMap<String, Vec<usize>>>,
        orientations: Option<BTreeMap<String, Vec<u8>>>,
        paths: Option<BTreeMap<String, Vec<usize>>>,
        path_orientations: Option<BTreeMap<String, Vec<u8>>>,
    ) -> PyResult<PyMesh> {
        let tags = mesh::Tags {
            boundaries: boundaries.unwrap_or_default(),
            subdomains: subdomains.unwrap_or_default(),
            orientations: orientations.unwrap_or_default(),
            paths: paths.unwrap_or_default(),
            path_orientations: path_orientations.unwrap_or_default(),
        };
        Ok(PyMesh { inner: Arc::new(self.inner.with_tags(tags).map_err(err)?) })
    }
    fn boundaries<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<i64>>> {
        tag_dict(py, &self.inner.tags.boundaries)
    }
    fn subdomains<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<i64>>> {
        tag_dict(py, &self.inner.tags.subdomains)
    }
    fn orientations<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<u8>>> {
        self.inner.tags.orientations.iter().map(|(k, v)| (k.clone(), v.clone().into_pyarray(py))).collect()
    }
    fn paths<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<i64>>> {
        tag_dict(py, &self.inner.tags.paths)
    }
    fn path_orientations<'py>(&self, py: Python<'py>) -> BTreeMap<String, Bound<'py, PyArray1<u8>>> {
        self.inner.tags.path_orientations.iter().map(|(k, v)| (k.clone(), v.clone().into_pyarray(py))).collect()
    }
    /// Edge index of each column of vertex indices (shape (2, n), any
    /// order), -1 if none (3D meshes).
    fn find_edges<'py>(&self, py: Python<'py>, verts: PyReadonlyArray2<i64>) -> Bound<'py, PyArray1<i64>> {
        let v = verts.as_array();
        let map = self.inner.edge_map();
        let out: Vec<i64> = (0..v.shape()[1])
            .map(|j| {
                let (a, b) = (v[[0, j]], v[[1, j]]);
                if a < 0 || b < 0 {
                    return -1;
                }
                let (a, b) = (a.min(b) as usize, a.max(b) as usize);
                map.get(&[a, b]).map_or(-1, |&e| e as i64)
            })
            .collect();
        out.into_pyarray(py)
    }
    /// Facet index of each column of vertex indices (shape (nvf, n)), -1 if none.
    fn find_facets<'py>(&self, py: Python<'py>, verts: PyReadonlyArray2<i64>) -> Bound<'py, PyArray1<i64>> {
        let v = verts.as_array();
        let out: Vec<i64> = (0..v.shape()[1])
            .map(|j| {
                let col: Vec<usize> = (0..v.shape()[0]).map(|i| v[[i, j]].max(0) as usize).collect();
                self.inner.find_facet(&col).map_or(-1, |f| f as i64)
            })
            .collect();
        out.into_pyarray(py)
    }
    fn element_midpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let m = self.inner.element_midpoints();
        to2d_t(py, self.inner.nelems(), self.inner.gdim, &m)
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.cell.name()
    }
    /// topological dimension
    #[getter]
    fn dim(&self) -> usize {
        self.inner.tdim()
    }
    /// geometric dimension (coordinates per point)
    #[getter]
    fn gdim(&self) -> usize {
        self.inner.gdim
    }
    #[getter]
    fn is_quadratic(&self) -> bool {
        self.inner.quadratic.is_some()
    }
    #[getter]
    fn nverts(&self) -> usize {
        self.inner.nverts()
    }
    #[getter]
    fn nelems(&self) -> usize {
        self.inner.nelems()
    }
    #[getter]
    fn nfacets(&self) -> usize {
        self.inner.topo().nfacets()
    }
    #[getter]
    fn nedges(&self) -> usize {
        self.inner.topo().edges.len()
    }
    fn p<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        to2d_t(py, self.inner.nverts(), self.inner.gdim, &self.inner.p)
    }
    fn t<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let t: Vec<i64> = self.inner.t.iter().map(|&x| x as i64).collect();
        to2d_t(py, self.inner.nelems(), self.inner.nvc(), &t)
    }
    fn facets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let topo = self.inner.topo();
        let f: Vec<i64> = topo.facets.iter().map(|&x| x as i64).collect();
        to2d_t(py, topo.nfacets(), topo.nvf, &f)
    }
    fn t2f<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let topo = self.inner.topo();
        let f: Vec<i64> = topo.t2f.iter().map(|&x| x as i64).collect();
        to2d_t(py, self.inner.nelems(), self.inner.cell.nfacets(), &f)
    }
    fn f2t<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let topo = self.inner.topo();
        let f: Vec<i64> = topo.f2t.iter().flat_map(|x| x.iter().map(|&y| if y == mesh::NONE { -1 } else { y as i64 })).collect();
        to2d_t(py, topo.nfacets(), 2, &f)
    }
    /// Edges of 3D meshes as (2, nedges) vertex pairs (lower index first).
    fn edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let topo = self.inner.topo();
        let e: Vec<i64> = topo.edges.iter().flat_map(|x| [x[0] as i64, x[1] as i64]).collect();
        to2d_t(py, topo.edges.len(), 2, &e)
    }
    /// Edges of each element (3D), (nedges per cell, nelems).
    fn t2e<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let topo = self.inner.topo();
        let e: Vec<i64> = topo.t2e.iter().map(|&x| x as i64).collect();
        to2d_t(py, self.inner.nelems(), self.inner.cell.nedges(), &e)
    }
    fn edge_midpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let m = self.inner.edge_midpoints();
        to2d_t(py, self.inner.topo().edges.len(), self.inner.gdim, &m)
    }
    fn boundary_edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let b: Vec<i64> = self.inner.boundary_edges().into_iter().map(|x| x as i64).collect();
        b.into_pyarray(py)
    }
    fn boundary_facets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let b: Vec<i64> = self.inner.boundary_facets().into_iter().map(|x| x as i64).collect();
        b.into_pyarray(py)
    }
    fn facet_midpoints<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let m = self.inner.facet_midpoints();
        to2d_t(py, self.inner.topo().nfacets(), self.inner.gdim, &m)
    }
}

/// The mesh without the kinds of tags skipped (boundaries, subdomains, paths).
fn stripped(m: &Arc<Mesh>, skip: [bool; 3]) -> Arc<Mesh> {
    if !skip.iter().any(|&s| s) {
        return Arc::clone(m);
    }
    let mut out = (**m).clone();
    let t = &mut out.tags;
    if skip[0] {
        t.boundaries.clear();
        t.orientations.clear();
    }
    if skip[1] {
        t.subdomains.clear();
    }
    if skip[2] {
        t.paths.clear();
        t.path_orientations.clear();
    }
    Arc::new(out)
}

#[pyclass(name = "Basis", module = "skfemx._core", frozen)]
struct PyBasis {
    inner: Arc<Basis>,
}

#[pymethods]
impl PyBasis {
    /// Basis(mesh, element, intorder=None, facets=None, side=0, edges=None,
    /// edge_ori=None): a cell basis, a facet basis on `facets` (side 1: the
    /// traces of the second element, at the points and with the normals of
    /// side 0) or an edge basis on `edges` (3D; `edge_ori` reverses tangents).
    #[new]
    #[pyo3(signature = (mesh, element, intorder=None, facets=None, side=0, edges=None, edge_ori=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        mesh: &PyMesh,
        element: &str,
        intorder: Option<usize>,
        facets: Option<Vec<usize>>,
        side: usize,
        edges: Option<Vec<usize>>,
        edge_ori: Option<Vec<u8>>,
    ) -> PyResult<Self> {
        let elem = Arc::new(Element::parse(element).map_err(err)?);
        let m = Arc::clone(&mesh.inner);
        let b = py
            .detach(|| match edges {
                Some(e) => Basis::on_edges(m, elem, intorder, e, edge_ori),
                None => Basis::with_side(m, elem, intorder, facets, side),
            })
            .map_err(err)?;
        Ok(PyBasis { inner: Arc::new(b) })
    }
    /// Facet bases: (outward normals (nitems, nq, gdim), global orientation
    /// signs (nitems, nq)), with `signs * normals` the same global normal
    /// from both sides of a facet.
    fn facet_normals<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<f64>>)> {
        let b = &self.inner;
        if !b.is_facet() {
            return Err(err("not a facet basis".into()));
        }
        let gtabs: Vec<geometry::GeoTab> = b.tables.iter().map(|t| geometry::GeoTab::new(&b.mesh, &t.points, false)).collect();
        let mut g = geometry::Geom::default();
        let needs = geometry::Needs { facet_sign: true, ..Default::default() };
        geometry::compute(&b.mesh, b.items.len(), |r| b.items[r], &b.tables, &gtabs, needs, &mut g);
        let (ni, nq, gd) = (b.items.len(), b.nq(), b.mesh.gdim);
        let n: Vec<f64> = g.n.iter().flat_map(|x| x[..gd].to_vec()).collect();
        let a = numpy::ndarray::Array3::from_shape_vec((ni, nq, gd), n).unwrap();
        Ok((a.into_pyarray(py).into_any(), to2d(py, ni, nq, g.fsign)))
    }
    /// eval_quadrature(x, what="value"|"grad"|"hess", component=0) ->
    /// (noutputs, nitems, nq): the DOF vector `x` interpolated at the
    /// quadrature points (outputs `(vdim,) (gdim,)` row-major), threaded
    /// over the items like assembly.
    #[pyo3(signature = (x, what="value", component=0))]
    fn eval_quadrature<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<'py, f64>, what: &str, component: usize) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let b = &self.inner;
        let c = b.elem.comps.get(component).ok_or_else(|| err("component index out of range".into()))?;
        let w = match what {
            "value" => 0,
            "grad" => 1,
            "hess" => return Err(PyValueError::new_err("second derivatives at quadrature points are not available")),
            _ => return Err(err(format!("unknown quantity '{what}' (use 'value', 'grad' or 'hess')"))),
        };
        let form = assemble::field_tape(component, c.vdim, c.vector, b.mesh.gdim, w);
        let xv = x.as_slice()?.to_vec();
        let bb = Arc::clone(b);
        let v = py
            .detach(move || assemble::evaluate_pointwise(&form, &bb, &[Field { basis: &bb, x: &xv }], &[]))
            .map_err(err)?;
        let (ni, nq) = (b.items.len(), b.nq());
        let no = v.len() / (ni * nq).max(1);
        Ok(numpy::ndarray::Array3::from_shape_vec((no, ni, nq), v).unwrap().into_pyarray(py))
    }
    /// Reference quadrature (scikit-fem's `basis.X`, `basis.W`): points
    /// `(tdim, nq)` and weights of the cell rule, of the facet rule in
    /// facet reference coordinates `(tdim - 1, nq)` on facet bases, of the
    /// rule on [0, 1] `(1, nq)` on edge bases.
    fn reference_quadrature<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>) {
        let b = &self.inner;
        let cell = b.mesh.cell;
        let r = match b.kind {
            assemble::ItemKind::Cell => quadrature::cell_rule(cell, b.order),
            assemble::ItemKind::Facet => quadrature::facet_rule(cell.facet_type(), b.order),
            assemble::ItemKind::Edge => quadrature::facet_rule(refcell::FacetType::Line, b.order),
        };
        let d = match b.kind {
            assemble::ItemKind::Cell => cell.dim(),
            assemble::ItemKind::Facet => cell.dim() - 1,
            assemble::ItemKind::Edge => 1,
        };
        let nq = r.points.len();
        let mut x = vec![0.0; d * nq];
        for (q, p) in r.points.iter().enumerate() {
            for k in 0..d {
                x[k * nq + q] = p[k];
            }
        }
        (to2d(py, d, nq, x), r.weights.into_pyarray(py))
    }
    /// Geometry at the quadrature points: {"x": (gdim, nitems, nq), "dx",
    /// "h": (nitems, nq), "n", "t": (gdim, nitems, nq) where available}.
    fn quadrature_geometry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = Arc::clone(&self.inner);
        let (ni, nq, gd) = (b.items.len(), b.nq(), b.mesh.gdim);
        let g = py.detach(move || assemble::quadrature_geometry(&b));
        let d = PyDict::new(py);
        let a3 = |v: Vec<f64>| numpy::ndarray::Array3::from_shape_vec((gd, ni, nq), v).unwrap().into_pyarray(py);
        d.set_item("x", a3(g.x))?;
        d.set_item("dx", to2d(py, ni, nq, g.dx))?;
        d.set_item("h", to2d(py, ni, nq, g.h))?;
        if let Some(n) = g.n {
            d.set_item("n", a3(n))?;
        }
        if let Some(t) = g.t {
            d.set_item("t", a3(t))?;
        }
        Ok(d)
    }
    #[getter(N)]
    fn n(&self) -> usize {
        self.inner.dofs.n
    }
    #[getter]
    fn nbfun(&self) -> usize {
        self.inner.elem.nbfun()
    }
    #[getter]
    fn nelems(&self) -> usize {
        self.inner.items.len()
    }
    #[getter]
    fn intorder(&self) -> usize {
        self.inner.order
    }
    #[getter]
    fn nqp(&self) -> usize {
        self.inner.nq()
    }
    fn dofnames(&self) -> Vec<String> {
        self.inner.elem.local.iter().map(|l| l.name.clone()).collect()
    }
    /// The global DOFs of the entities of kind 0 = vertices, 1 = edges (3D),
    /// 2 = facets, 3 = elements: `(dofs per entity, nentities)`, scikit-fem's
    /// `nodal_dofs`, `edge_dofs`, `facet_dofs`, `interior_dofs`.
    fn entity_dof_array<'py>(&self, py: Python<'py>, kind: usize) -> PyResult<Bound<'py, PyArray2<i64>>> {
        if kind > 3 {
            return Err(err("entity kind must be 0..3".to_string()));
        }
        let b = &self.inner;
        let c = b.elem.counts[kind];
        let n = b.mesh.nentities(kind);
        let off = b.dofs.offsets[kind];
        let d: Vec<i64> = (0..c).flat_map(|slot| (0..n).map(move |g| (off + g * c + slot) as i64)).collect();
        Ok(to2d(py, c, n, d))
    }
    fn element_dofs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let d: Vec<i64> = self.inner.dofs.element_dofs.iter().map(|&x| x as i64).collect();
        to2d_t(py, self.inner.mesh.nelems(), self.inner.dofs.nbfun, &d)
    }
    fn doflocs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let d = self.inner.dofs.doflocs(&self.inner.mesh, &self.inner.elem);
        to2d_t(py, self.inner.dofs.n, self.inner.mesh.gdim, &d)
    }
    /// Dofs on the given facets: (global dofs, local dof index of each).
    fn facet_dofs<'py>(&self, py: Python<'py>, facets: Vec<usize>) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let nf = self.inner.mesh.topo().nfacets();
        if facets.iter().any(|&f| f >= nf) {
            return Err(err("facet index out of range".into()));
        }
        let fd = self.inner.dofs.facet_dofs(&self.inner.mesh, &self.inner.elem, &facets);
        let g: Vec<i64> = fd.iter().map(|x| x.0 as i64).collect();
        let l: Vec<i64> = fd.iter().map(|x| x.1 as i64).collect();
        Ok((g.into_pyarray(py), l.into_pyarray(py)))
    }
    /// probes(points (gdim, npts)) -> SparseMatrix (ncomp * npts, N): the
    /// values of the basis functions at the points (scikit-fem's
    /// `CellBasis.probes`), rows `c * npts + p` for scalar component `c`.
    fn probes(&self, py: Python<'_>, points: PyReadonlyArray2<f64>) -> PyResult<PySparse> {
        let a = points.as_array();
        let g = self.inner.mesh.gdim;
        if a.shape()[0] != g {
            return Err(err(format!("points must have shape ({g}, npts)")));
        }
        let pts: Vec<[f64; 3]> = (0..a.shape()[1])
            .map(|j| {
                let mut x = [0.0; 3];
                for d in 0..g {
                    x[d] = a[[d, j]];
                }
                x
            })
            .collect();
        let b = Arc::clone(&self.inner);
        let ncols = b.dofs.n;
        let csr = py
            .detach(move || probe::probes(&b, &pts).map(|(n, r, c, v)| Csr::from_triplets(n, ncols, &r, &c, &v)))
            .map_err(err)?;
        Ok(PySparse::wrap(csr))
    }
    /// Dofs of the given vertices, edges (3D), facets and elements (each
    /// entity alone, not its closure): (global dofs, local dof index of each).
    fn entity_dofs<'py>(
        &self,
        py: Python<'py>,
        vertices: Vec<usize>,
        edges: Vec<usize>,
        facets: Vec<usize>,
        elements: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let m = &self.inner.mesh;
        let mut marked: [Vec<bool>; 4] = Default::default();
        for (kind, ix) in [vertices, edges, facets, elements].into_iter().enumerate() {
            if ix.is_empty() {
                continue;
            }
            let n = m.nentities(kind);
            if ix.iter().any(|&i| i >= n) {
                let what = ["vertex", "edge", "facet", "element"][kind];
                return Err(err(format!("{what} index out of range")));
            }
            marked[kind] = vec![false; n];
            for i in ix {
                marked[kind][i] = true;
            }
        }
        let fd = self.inner.dofs.entity_dofs(m, &self.inner.elem, &marked);
        let g: Vec<i64> = fd.iter().map(|x| x.0 as i64).collect();
        let l: Vec<i64> = fd.iter().map(|x| x.1 as i64).collect();
        Ok((g.into_pyarray(py), l.into_pyarray(py)))
    }
    /// sample(x, refpoints (dim, nloc), elements, grads) -> (points
    /// (nel * nloc, dim), values (ncomp, nel * nloc) or None, gradients
    /// (ncomp, dim, nel * nloc) or None)
    #[pyo3(signature = (x, refpoints, elements, grads=false))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        x: Option<PyReadonlyArray1<'py, f64>>,
        refpoints: PyReadonlyArray2<'py, f64>,
        elements: Vec<usize>,
        grads: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray2<f64>>>, Option<Bound<'py, PyAny>>)> {
        let r = refpoints.as_array();
        let dim = self.inner.mesh.tdim();
        let gdim = self.inner.mesh.gdim;
        if r.shape()[0] != dim {
            return Err(err(format!("refpoints must have shape ({dim}, n)")));
        }
        let xi: Vec<[f64; 3]> = (0..r.shape()[1])
            .map(|q| {
                let mut a = [0.0; 3];
                for d in 0..dim {
                    a[d] = r[[d, q]];
                }
                a
            })
            .collect();
        let xv: Option<Vec<f64>> = match &x {
            Some(a) => Some(a.as_array().iter().copied().collect()),
            None => None,
        };
        let b = Arc::clone(&self.inner);
        let s = py.detach(move || sample::sample(&b, xv.as_deref(), &xi, &elements, grads)).map_err(err)?;
        let npts = s.points.len() / gdim;
        let pts = to2d(py, npts, gdim, s.points);
        if x.is_none() {
            return Ok((pts, None, None));
        }
        let vals = to2d(py, s.ncomp, npts, s.values);
        let g = if grads {
            let a = numpy::ndarray::Array3::from_shape_vec((s.ncomp, gdim, npts), s.grads).unwrap();
            Some(a.into_pyarray(py).into_any())
        } else {
            None
        };
        Ok((pts, Some(vals), g))
    }

    /// Map from the global numbering of component `c` (as a standalone
    /// element) to the global dofs of this (composite) basis.
    fn component_dofs<'py>(&self, py: Python<'py>, c: usize) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let elem = &self.inner.elem;
        if c >= elem.comps.len() {
            return Err(err("component index out of range".into()));
        }
        let sub = Element::parse(&elem.component_spec(c)).map_err(err)?;
        let mesh = &self.inner.mesh;
        let sd = Dofs::new(mesh, &sub);
        let mut out = vec![-1i64; sd.n];
        let nb = elem.nbfun();
        for e in 0..mesh.nelems() {
            let mut jj = 0;
            for (j, ld) in elem.local.iter().enumerate() {
                if ld.comp == c {
                    out[sd.element_dofs[e * sd.nbfun + jj]] = self.inner.dofs.element_dofs[e * nb + j] as i64;
                    jj += 1;
                }
            }
        }
        Ok(out.into_pyarray(py))
    }
}

#[pyclass(name = "Form", module = "skfemx._core", frozen)]
struct PyForm {
    inner: CompiledForm,
}

#[pymethods]
impl PyForm {
    fn __repr__(&self) -> String {
        format!(
            "<compiled {:?} form: {} coefficient(s), {} registers, {} instructions>",
            self.inner.kind,
            self.inner.outputs.len(),
            self.inner.nregs,
            self.inner.tape.len()
        )
    }
}

/// compile_nonlinear_form(nodes, root, hessian) -> (jacobian form, residual form)
#[pyfunction]
fn compile_nonlinear_form(nodes: Vec<(String, Vec<usize>, Vec<i64>, Vec<f64>, Vec<usize>)>, root: usize, hessian: bool) -> PyResult<(PyForm, PyForm)> {
    let nodes: Vec<TNode> = nodes
        .into_iter()
        .map(|(op, args, ints, floats, shape)| TNode { op, args, ints, floats, shape })
        .collect();
    let (j, r) = compile_nonlinear(&nodes, root, hessian).map_err(err)?;
    Ok((PyForm { inner: j }, PyForm { inner: r }))
}

/// (symbolic factorisations built, reused, numeric factorisations)
#[pyfunction]
fn solver_stats() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (sparse::SYMBOLIC_BUILT.load(Relaxed), sparse::SYMBOLIC_REUSED.load(Relaxed), sparse::NUMERIC_FACTORIZATIONS.load(Relaxed))
}

#[pyfunction]
fn clear_symbolic_cache() {
    sparse::clear_symbolic_cache()
}

/// compile_form(nodes, root, kind, kernel=None) where nodes = [(op, args,
/// ints, floats, shape)]; `kernel` = (name, params) tags a predefined form
/// with its handwritten kernel ("laplace", "mass", "vector_laplace",
/// "elasticity" with [lambda, mu]).
#[pyfunction]
#[pyo3(signature = (nodes, root, kind, kernel=None))]
fn compile_form(nodes: Vec<(String, Vec<usize>, Vec<i64>, Vec<f64>, Vec<usize>)>, root: usize, kind: &str, kernel: Option<(String, Vec<f64>)>) -> PyResult<PyForm> {
    let kernel = match kernel {
        None => None,
        Some((name, p)) => Some(match (name.as_str(), p.as_slice()) {
            ("laplace", []) => form::Kernel::Laplace,
            ("mass", []) => form::Kernel::Mass,
            ("vector_laplace", []) => form::Kernel::VectorLaplace,
            ("elasticity", [l, m]) => form::Kernel::Elasticity { lambda: *l, mu: *m },
            _ => return Err(err(format!("unknown kernel '{name}'"))),
        }),
    };
    let kind = match kind {
        "bilinear" => FormKind::Bilinear,
        "linear" => FormKind::Linear,
        "functional" => FormKind::Functional,
        "pointwise" => FormKind::Pointwise,
        _ => return Err(err(format!("unknown form kind '{kind}'"))),
    };
    let nodes: Vec<TNode> = nodes
        .into_iter()
        .map(|(op, args, ints, floats, shape)| TNode { op, args, ints, floats, shape })
        .collect();
    let mut inner = compile(&nodes, root, kind).map_err(err)?;
    inner.kernel = kernel;
    Ok(PyForm { inner })
}

/// (data, indices, indptr) as NumPy arrays, indices as int32 when `big`
/// (the largest index-like quantity) fits, int64 otherwise.
fn compressed_arrays<'py>(
    py: Python<'py>,
    vals: Vec<f64>,
    idx: &[usize],
    ptr: &[usize],
    big: usize,
) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyAny>, Bound<'py, PyAny>) {
    let data = vals.into_pyarray(py);
    if big <= i32::MAX as usize {
        let i: Vec<i32> = idx.iter().map(|&x| x as i32).collect();
        let p: Vec<i32> = ptr.iter().map(|&x| x as i32).collect();
        (data, i.into_pyarray(py).into_any(), p.into_pyarray(py).into_any())
    } else {
        let i: Vec<i64> = idx.iter().map(|&x| x as i64).collect();
        let p: Vec<i64> = ptr.iter().map(|&x| x as i64).collect();
        (data, i.into_pyarray(py).into_any(), p.into_pyarray(py).into_any())
    }
}

#[pyclass(name = "SparseMatrix", module = "skfemx._core", frozen)]
struct PySparse {
    inner: Arc<Csr>,
}

impl PySparse {
    fn wrap(c: Csr) -> PySparse {
        PySparse { inner: Arc::new(c) }
    }
}

#[pymethods]
impl PySparse {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.nrows, self.inner.ncols)
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }
    /// whether solves may reuse the symbolic factorisation
    #[getter]
    fn reuses_symbolic(&self) -> bool {
        self.inner.reuse
    }
    /// alpha * self + beta * other
    #[pyo3(signature = (other, alpha=1.0, beta=1.0))]
    fn add(&self, other: &PySparse, alpha: f64, beta: f64) -> PyResult<PySparse> {
        Ok(PySparse::wrap(self.inner.add(&other.inner, alpha, beta).map_err(err)?))
    }
    fn scale(&self, a: f64) -> PySparse {
        PySparse::wrap(self.inner.scale(a))
    }
    fn transpose(&self) -> PySparse {
        PySparse::wrap(self.inner.transpose())
    }
    /// rows `rows` zeroed, their diagonal entries set to `diag`
    #[pyo3(signature = (rows, diag=1.0))]
    fn enforce_rows(&self, rows: Vec<usize>, diag: f64) -> PyResult<PySparse> {
        if self.inner.nrows != self.inner.ncols {
            return Err(err("enforce: the matrix must be square".into()));
        }
        if rows.iter().any(|&r| r >= self.inner.nrows) {
            return Err(err("enforce: index out of range".into()));
        }
        Ok(PySparse::wrap(self.inner.enforce_rows(&rows, diag)))
    }
    fn submatrix(&self, rows: Vec<usize>, cols: Vec<usize>) -> PyResult<PySparse> {
        if rows.iter().any(|&r| r >= self.inner.nrows) || cols.iter().any(|&c| c >= self.inner.ncols) {
            return Err(err("submatrix: index out of range".into()));
        }
        Ok(PySparse::wrap(self.inner.submatrix(&rows, &cols)))
    }
    fn matvec<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_slice()?;
        Ok(self.inner.matvec(x).map_err(err)?.into_pyarray(py))
    }
    /// CSR arrays (data, indices, indptr) for scipy.sparse.csr_matrix. The
    /// index arrays are int32 when nnz and the shape fit (scipy's default
    /// index type, so scipy keeps them as they are), int64 otherwise.
    fn csr<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyAny>, Bound<'py, PyAny>) {
        let c = &self.inner;
        compressed_arrays(py, c.vals.clone(), &c.colidx, &c.rowptr, c.nnz().max(c.nrows).max(c.ncols))
    }
    /// CSC arrays (data, indices, indptr) for scipy.sparse.csc_matrix
    /// (computed through the transpose; kept for compatibility).
    fn csc<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyAny>, Bound<'py, PyAny>) {
        let t = self.inner.transpose();
        let big = t.nnz().max(t.nrows).max(t.ncols);
        compressed_arrays(py, t.vals, &t.colidx, &t.rowptr, big)
    }
    fn toarray<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let c = &self.inner;
        let mut d = vec![0.0; c.nrows * c.ncols];
        for i in 0..c.nrows {
            for k in c.rowptr[i]..c.rowptr[i + 1] {
                d[i * c.ncols + c.colidx[k]] += c.vals[k];
            }
        }
        to2d(py, c.nrows, c.ncols, d)
    }
    /// Numeric Cholesky factorization for repeated solves.
    fn cholesky(&self, py: Python<'_>) -> PyResult<PyCholesky> {
        let a = Arc::clone(&self.inner);
        let f = py.detach(move || a.cholesky()).map_err(err)?;
        Ok(PyCholesky { inner: Arc::new(f), n: self.inner.nrows })
    }
    #[pyo3(signature = (b, method="auto"))]
    fn solve<'py>(&self, py: Python<'py>, b: PyReadonlyArray1<f64>, method: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let b = b.as_slice()?.to_vec();
        let a = Arc::clone(&self.inner);
        let m = method.to_string();
        let x = py.detach(move || a.solve(&b, &m)).map_err(err)?;
        Ok(x.into_pyarray(py))
    }
    /// krylov(method, b, x0=None, rtol=1e-8, atol=0, maxiter=None,
    /// restart=20, pc=None) -> (x, iterations, relative residual, converged):
    /// "cg", "gmres" (maxiter: restart cycles) or "bicgstab", threaded over
    /// row blocks. `pc`: None, "diag" (Jacobi of this matrix), a
    /// SparseMatrix (Jacobi of its diagonal) or an Ilu. `maxiter` defaults
    /// to 10 n.
    #[pyo3(signature = (method, b, x0=None, rtol=1e-8, atol=0.0, maxiter=None, restart=20, pc=None))]
    #[allow(clippy::too_many_arguments)]
    fn krylov<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        b: PyReadonlyArray1<f64>,
        x0: Option<PyReadonlyArray1<f64>>,
        rtol: f64,
        atol: f64,
        maxiter: Option<usize>,
        restart: usize,
        pc: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, f64, bool)> {
        use iterative::Precond;
        let a = Arc::clone(&self.inner);
        let pc = match pc {
            None => Precond::None,
            Some(p) if p.extract::<String>().is_ok_and(|s| s == "diag") => {
                if method == "cg" { Precond::jacobi_spd(&a) } else { Precond::jacobi(&a) }.map_err(err)?
            }
            Some(p) => {
                if let Ok(m) = p.cast::<PySparse>() {
                    Precond::jacobi(&m.get().inner).map_err(err)?
                } else if let Ok(f) = p.cast::<PyIlu>() {
                    Precond::Ilu(Arc::clone(&f.get().inner))
                } else {
                    return Err(err("unknown preconditioner: use None, 'diag', a matrix or an Ilu".into()));
                }
            }
        };
        let b = b.as_slice()?.to_vec();
        let x0 = match x0 {
            Some(v) => Some(v.as_slice()?.to_vec()),
            None => None,
        };
        let maxiter = maxiter.unwrap_or(10 * a.nrows.max(1));
        let m = method.to_string();
        let info = py
            .detach(move || match m.as_str() {
                "cg" => iterative::pcg(&a, &b, x0.as_deref(), rtol, atol, maxiter, &pc),
                "gmres" => iterative::gmres(&a, &b, x0.as_deref(), rtol, atol, maxiter, restart, &pc),
                "bicgstab" => iterative::bicgstab(&a, &b, x0.as_deref(), rtol, atol, maxiter, &pc),
                _ => Err(format!("unknown Krylov method '{m}' (use 'cg', 'gmres' or 'bicgstab')")),
            })
            .map_err(err)?;
        Ok((info.x.into_pyarray(py), info.iterations, info.residual, info.converged))
    }
    /// ilu(drop_tol=None, fill_factor=None): ILU(0) without arguments, ILUT
    /// with them (see `src/ilu.rs`).
    #[pyo3(signature = (drop_tol=None, fill_factor=None))]
    fn ilu(&self, py: Python<'_>, drop_tol: Option<f64>, fill_factor: Option<f64>) -> PyResult<PyIlu> {
        let a = Arc::clone(&self.inner);
        let f = py
            .detach(move || match (drop_tol, fill_factor) {
                (None, None) => ilu::Ilu::ilu0(&a),
                (d, f) => ilu::Ilu::ilut(&a, d.unwrap_or(1e-4), f.unwrap_or(20.0)),
            })
            .map_err(err)?;
        Ok(PyIlu { inner: Arc::new(f) })
    }
    /// eigsh(M, k, sigma=None, which="LM", ncv=None, tol=None, maxiter=None,
    /// factor="lu") -> (eigenvalues (k,), eigenvectors (n, k), converged,
    /// factorization): this matrix A, A x = lambda M x, the k eigenvalues
    /// nearest sigma (shift-invert; A - sigma M factored with "lu" or
    /// "cholesky", LU if it is not positive definite), or without sigma those
    /// of largest magnitude ("LM") or value ("LA").
    #[pyo3(signature = (m, k, sigma=None, which="LM", ncv=None, tol=None, maxiter=None, factor="lu"))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn eigsh<'py>(
        &self,
        py: Python<'py>,
        m: &PySparse,
        k: usize,
        sigma: Option<f64>,
        which: &str,
        ncv: Option<usize>,
        tol: Option<f64>,
        maxiter: Option<usize>,
        factor: &str,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, bool, &'static str)> {
        let factor = match factor {
            "lu" => eigen::Factor::Lu,
            "cholesky" => eigen::Factor::Cholesky,
            f => return Err(err(format!("unknown factorization '{f}' (use 'lu' or 'cholesky')"))),
        };
        let w = match (which, sigma.is_some()) {
            ("LM", _) => eigen::Which::LargestMagnitude,
            ("LA", false) => eigen::Which::LargestAlgebraic,
            _ => {
                return Err(err(format!(
                    "which='{which}' is not supported{}: use 'LM' (nearest sigma with a shift), or 'LA' without sigma",
                    if sigma.is_some() { " with sigma" } else { "" }
                )))
            }
        };
        let (a, mm) = (Arc::clone(&self.inner), Arc::clone(&m.inner));
        let e = py.detach(move || eigen::eigsh(&a, &mm, k, sigma, w, ncv, tol, maxiter, factor)).map_err(err)?;
        let n = self.inner.nrows;
        let mut x = vec![0.0; n * k];
        for (j, v) in e.vectors.iter().enumerate() {
            for i in 0..n {
                x[i * k + j] = v[i];
            }
        }
        Ok((e.values.into_pyarray(py), to2d(py, n, k, x), e.converged, e.factorization))
    }
    /// (ordering, nnz(L), predicted flops, supernodes) of skfemx's symbolic analysis
    fn symbolic_info(&self) -> (String, usize, f64, usize) {
        let c = &self.inner;
        let s = direct::Symbolic::analyze(c.nrows, &c.rowptr, &c.colidx);
        (s.ordering.to_string(), s.nnz_l, s.flops, s.nsuper())
    }
    /// AMD fill-reducing order (perm[new] = old) of the pattern of A + A^T, as
    /// used by the Cholesky and LU factorisations.
    fn amd_order(&self, py: Python<'_>) -> Vec<usize> {
        let c = Arc::clone(&self.inner);
        py.detach(move || direct::symbolic::amd_of_csc(c.nrows, &c.rowptr, &c.colidx))
    }
    /// benchmark Cholesky with skfemx's own order or a user order:
    /// (ordering, nnz(L), flops, nsuper, t_analyze, t_factor, t_solve, rel. residual)
    #[pyo3(signature = (b, order=None, reps=3))]
    fn bench_cholesky(&self, py: Python<'_>, b: Vec<f64>, order: Option<Vec<usize>>, reps: usize) -> PyResult<(String, usize, f64, usize, f64, f64, f64, f64)> {
        let c = Arc::clone(&self.inner);
        py.detach(move || {
            use std::time::Instant;
            let t = Instant::now();
            let s = Arc::new(direct::Symbolic::analyze_with(c.nrows, &c.rowptr, &c.colidx, order));
            let ta = t.elapsed().as_secs_f64();
            let (mut tf, mut ts) = (f64::INFINITY, f64::INFINITY);
            let mut x = vec![];
            for _ in 0..reps.max(1) {
                let t = Instant::now();
                let f = direct::CholFactor::factor(Arc::clone(&s), &c.rowptr, &c.colidx, &c.vals).map_err(err)?;
                tf = tf.min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                x = f.solve(&b);
                ts = ts.min(t.elapsed().as_secs_f64());
            }
            let mut r = b.clone();
            let ax = c.matvec(&x).map_err(err)?;
            for (ri, a) in r.iter_mut().zip(&ax) { *ri -= a; }
            let nr = r.iter().map(|v| v*v).sum::<f64>().sqrt() / b.iter().map(|v| v*v).sum::<f64>().sqrt();
            Ok((s.ordering.to_string(), s.nnz_l, s.flops, s.nsuper(), ta, tf, ts, nr))
        })
    }
    /// number of delayed pivots in skfemx's LU of this matrix
    fn lu_delayed(&self) -> PyResult<usize> {
        let c = &self.inner;
        let s = std::sync::Arc::new(direct::Symbolic::analyze(c.nrows, &c.rowptr, &c.colidx));
        Ok(direct::LuFactor::factor_csr(s, &c.rowptr, &c.colidx, &c.vals).map_err(err)?.delayed)
    }
    #[staticmethod]
    fn bmat(blocks: Vec<Vec<Option<PyRef<PySparse>>>>) -> PyResult<PySparse> {
        let grid: Vec<Vec<Option<&Csr>>> =
            blocks.iter().map(|r| r.iter().map(|b| b.as_ref().map(|b| &*b.inner)).collect()).collect();
        Ok(PySparse::wrap(Csr::bmat(&grid).map_err(err)?))
    }
    #[staticmethod]
    fn from_triplets(nrows: usize, ncols: usize, rows: Vec<usize>, cols: Vec<usize>, vals: Vec<f64>) -> PySparse {
        PySparse::wrap(Csr::from_triplets(nrows, ncols, &rows, &cols, &vals))
    }
}

type FieldArg<'py> = (PyRef<'py, PyBasis>, PyReadonlyArray1<'py, f64>);
/// Quadrature-point data: (contiguous values, flattened `(ncomp, nitems, nq)`;
/// ncomp). Python copies the arrays when `assemble` is called; they are read
/// in place here.
type QDataArg<'py> = (PyReadonlyArray1<'py, f64>, usize);

fn run(
    py: Python<'_>,
    form: &PyForm,
    ubasis: &PyBasis,
    vbasis: &PyBasis,
    fields: Vec<FieldArg<'_>>,
    qdata: Vec<QDataArg<'_>>,
    cache: bool,
) -> PyResult<Assembled> {
    let fdata: Vec<(Arc<Basis>, Vec<f64>)> = fields
        .iter()
        .map(|(b, x)| Ok((Arc::clone(&b.inner), x.as_slice()?.to_vec())))
        .collect::<PyResult<_>>()?;
    let qs: Vec<QArg> = qdata
        .iter()
        .map(|(a, n)| Ok(QArg { data: a.as_slice()?, ncomp: *n }))
        .collect::<PyResult<_>>()?;
    let (u, v) = (Arc::clone(&ubasis.inner), Arc::clone(&vbasis.inner));
    let f = &form.inner;
    py.detach(|| {
        let fs: Vec<Field> = fdata.iter().map(|(b, x)| Field { basis: b, x }).collect();
        // same object => share physical gradient tables
        if Arc::ptr_eq(&u, &v) {
            assemble_with(f, &u, &u, &fs, &qs, cache)
        } else {
            assemble_with(f, &u, &v, &fs, &qs, cache)
        }
    })
    .map_err(err)
}

/// evaluate_pointwise(form, basis, fields, qdata=[]) -> (noutputs, nitems, nq)
#[pyfunction]
#[pyo3(signature = (form, basis, fields, qdata=Vec::new()))]
fn evaluate_pointwise<'py>(py: Python<'py>, form: &PyForm, basis: &PyBasis, fields: Vec<FieldArg<'py>>, qdata: Vec<QDataArg<'py>>) -> PyResult<Bound<'py, PyArray3<f64>>> {
    if form.inner.kind != FormKind::Pointwise {
        return Err(err("not a pointwise form".into()));
    }
    let (ni, nq) = (basis.inner.items.len(), basis.inner.nq());
    match run(py, form, basis, basis, fields, qdata, false)? {
        Assembled::Points(v) => Ok(numpy::ndarray::Array3::from_shape_vec((form.inner.outputs.len(), ni, nq), v).unwrap().into_pyarray(py)),
        _ => Err(err("not a pointwise form".into())),
    }
}

/// An incomplete LU factorization (a preconditioner), see `src/ilu.rs`.
#[pyclass(name = "Ilu", module = "skfemx._core", frozen)]
struct PyIlu {
    inner: Arc<ilu::Ilu>,
}

#[pymethods]
impl PyIlu {
    /// z = (L U)^-1 r
    fn apply<'py>(&self, py: Python<'py>, r: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let r = r.as_slice()?;
        if r.len() != self.inner.n {
            return Err(err("apply: vector of the wrong length".into()));
        }
        let mut z = vec![0.0; r.len()];
        self.inner.apply(r, &mut z);
        Ok(z.into_pyarray(py))
    }
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }
    /// pivots replaced by the diagonal shift
    #[getter]
    fn shifted(&self) -> usize {
        self.inner.shifted
    }
    /// rows with a weak diagonal moved after the others
    #[getter]
    fn moved(&self) -> usize {
        self.inner.moved()
    }
}

/// A numeric Cholesky factorization kept for repeated solves.
#[pyclass(name = "Cholesky", module = "skfemx._core", frozen)]
struct PyCholesky {
    inner: Arc<direct::CholFactor>,
    n: usize,
}

#[pymethods]
impl PyCholesky {
    fn solve<'py>(&self, py: Python<'py>, b: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let b = b.as_slice()?.to_vec();
        if b.len() != self.n {
            return Err(err("solve: right-hand side has wrong length".into()));
        }
        let f = Arc::clone(&self.inner);
        let x = py.detach(move || f.solve(&b));
        if x.iter().any(|v| !v.is_finite()) {
            return Err(err("solve: solution contains non-finite values".into()));
        }
        Ok(x.into_pyarray(py))
    }
}

/// Assembled straight into CSC storage (see `partition`).  With `cache=True`
/// the full element blocks (explicit zeros included) are kept, so the pattern
/// is value-independent: the pattern and the position of every element-matrix
/// entry are cached on the trial basis and solves reuse the symbolic
/// factorisation.
#[pyfunction]
#[pyo3(signature = (form, ubasis, vbasis, fields, cache=false, qdata=Vec::new()))]
fn assemble_bilinear(py: Python<'_>, form: &PyForm, ubasis: &PyBasis, vbasis: &PyBasis, fields: Vec<FieldArg<'_>>, cache: bool, qdata: Vec<QDataArg<'_>>) -> PyResult<PySparse> {
    let t = std::time::Instant::now();
    let assembled = run(py, form, ubasis, vbasis, fields, qdata, cache)?;
    if std::env::var("SKFEMX_PROFILE").is_ok() {
        eprintln!("  core assembly: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    match assembled {
        Assembled::Matrix(c) => Ok(PySparse::wrap(c)),
        _ => Err(err("not a bilinear form".into())),
    }
}

#[pyfunction]
#[pyo3(signature = (form, vbasis, fields, qdata=Vec::new()))]
fn assemble_linear<'py>(py: Python<'py>, form: &PyForm, vbasis: &PyBasis, fields: Vec<FieldArg<'py>>, qdata: Vec<QDataArg<'py>>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    match run(py, form, vbasis, vbasis, fields, qdata, false)? {
        Assembled::Vector(b) => Ok(b.into_pyarray(py)),
        _ => Err(err("not a linear form".into())),
    }
}

#[pyfunction]
#[pyo3(signature = (form, basis, fields, qdata=Vec::new()))]
fn assemble_functional(py: Python<'_>, form: &PyForm, basis: &PyBasis, fields: Vec<FieldArg<'_>>, qdata: Vec<QDataArg<'_>>) -> PyResult<f64> {
    match run(py, form, basis, basis, fields, qdata, false)? {
        Assembled::Scalar(s) => Ok(s),
        _ => Err(err("not a functional".into())),
    }
}

fn fields_to_py<'py>(py: Python<'py>, fields: &[io::Field]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for f in fields {
        let n = if f.ncomp == 0 { 0 } else { f.data.len() / f.ncomp };
        if f.int {
            let v: Vec<i64> = f.data.iter().map(|&x| x as i64).collect();
            if f.ncomp == 1 {
                d.set_item(&f.name, v.into_pyarray(py))?;
            } else {
                d.set_item(&f.name, to2d(py, n, f.ncomp, v))?;
            }
        } else if f.ncomp == 1 {
            d.set_item(&f.name, f.data.clone().into_pyarray(py))?;
        } else {
            d.set_item(&f.name, to2d(py, n, f.ncomp, f.data.clone()))?;
        }
    }
    Ok(d)
}

type FieldIn<'py> = (String, PyReadonlyArray2<'py, f64>, bool);

fn fields_from_py(fields: Vec<FieldIn<'_>>) -> PyResult<Vec<io::Field>> {
    fields
        .into_iter()
        .map(|(name, a, int)| {
            let a = a.as_array();
            let ncomp = a.shape()[1];
            Ok(io::Field { name, ncomp, data: a.iter().copied().collect(), int })
        })
        .collect()
}

/// read_mesh(format, data, cell_type=None, read_data=True) -> dict with the
/// Rust mesh (tags included), p, t, cell_type, point_data, cell_data and
/// warnings. With read_data=False the point and cell data are skipped (the
/// fields that carry tags are still read) and returned empty.
#[pyfunction]
#[pyo3(signature = (format, data, cell_type=None, read_data=true))]
fn read_mesh<'py>(py: Python<'py>, format: &str, data: &[u8], cell_type: Option<&str>, read_data: bool) -> PyResult<Bound<'py, PyDict>> {
    let force = match cell_type {
        None => None,
        Some(k) => Some(io::Kind::of_cell(CellType::from_str(k).ok_or_else(|| err(format!("unknown cell type '{k}'")))?)),
    };
    let fmt = format.to_string();
    let bytes = data.to_vec();
    let out = py
        .detach(move || {
            let raw = match fmt.as_str() {
                "gmsh" => io::gmsh::read(&bytes, read_data),
                "vtk" => io::vtk::read_legacy(&bytes, read_data),
                "vtu" => io::vtk::read_xml(&bytes, read_data),
                _ => Err(format!("unknown mesh format '{fmt}'")),
            }?;
            io::build(raw, force)
        })
        .map_err(err)?;
    let d = PyDict::new(py);
    let m = Arc::new(out.mesh);
    let pm = PyMesh { inner: Arc::clone(&m) };
    d.set_item("cell_type", m.cell.name())?;
    d.set_item("p", pm.p(py))?;
    d.set_item("t", pm.t(py))?;
    d.set_item("gdim", m.gdim)?;
    d.set_item("quadratic", m.quadratic.is_some())?;
    d.set_item("boundaries", pm.boundaries(py))?;
    d.set_item("subdomains", pm.subdomains(py))?;
    d.set_item("orientations", pm.orientations(py))?;
    d.set_item("paths", pm.paths(py))?;
    d.set_item("path_orientations", pm.path_orientations(py))?;
    d.set_item("point_data", fields_to_py(py, &out.point_data)?)?;
    d.set_item("cell_data", fields_to_py(py, &out.cell_data)?)?;
    d.set_item("warnings", out.warnings)?;
    d.set_item("mesh", Py::new(py, pm)?)?;
    Ok(d)
}

/// write_mesh(format, mesh, point_data, cell_data, binary, compress, skfem_tags) -> bytes
/// where fields are [(name, array of shape (n, ncomp), is_int)].
#[pyfunction]
#[pyo3(signature = (format, mesh, point_data, cell_data, binary=false, compress=false, skfem_tags=true))]
fn write_mesh<'py>(
    py: Python<'py>,
    format: &str,
    mesh: &PyMesh,
    point_data: Vec<FieldIn<'py>>,
    cell_data: Vec<FieldIn<'py>>,
    binary: bool,
    compress: bool,
    skfem_tags: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let pd = fields_from_py(point_data)?;
    let cd = fields_from_py(cell_data)?;
    let m = Arc::clone(&mesh.inner);
    let fmt = format.to_string();
    let buf = py
        .detach(move || match fmt.as_str() {
            "msh41" => io::gmsh::write(&m, &pd, &cd, true, binary),
            "msh22" => io::gmsh::write(&m, &pd, &cd, false, binary),
            "vtk" => io::vtk::write_legacy(&m, &pd, &cd, binary, skfem_tags),
            "vtu" => io::vtk::write_xml(&m, &pd, &cd, binary, compress, skfem_tags),
            _ => Err(format!("unknown mesh format '{fmt}'")),
        })
        .map_err(err)?;
    Ok(PyBytes::new(py, &buf))
}

/// scikit-fem's point welding (see `skfemx.visuals.data`)
#[pyfunction]
fn weld<'py>(py: Python<'py>, points: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let a = points.as_array();
    let gdim = a.shape()[1];
    let v: Vec<f64> = a.iter().copied().collect();
    Ok(sample::weld(&v, gdim).into_pyarray(py))
}

#[pyfunction]
fn func_names() -> Vec<&'static str> {
    form::FUNCS.to_vec()
}

/// Threads available to data-parallel loops (1 without the `parallel` feature
/// and in WebAssembly).
pub fn parallel_threads() -> usize {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    return rayon::current_num_threads();
    #[cfg(not(all(feature = "parallel", not(target_os = "emscripten"))))]
    return 1;
}

#[pyfunction]
fn parallel_enabled() -> bool {
    cfg!(all(feature = "parallel", not(target_os = "emscripten")))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMesh>()?;
    m.add_class::<PyBasis>()?;
    m.add_class::<PyForm>()?;
    m.add_class::<PySparse>()?;
    m.add_function(wrap_pyfunction!(compile_form, m)?)?;
    m.add_function(wrap_pyfunction!(compile_nonlinear_form, m)?)?;
    m.add_function(wrap_pyfunction!(solver_stats, m)?)?;
    m.add_function(wrap_pyfunction!(clear_symbolic_cache, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_bilinear, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_linear, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_functional, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_pointwise, m)?)?;
    m.add_class::<PyCholesky>()?;
    m.add_class::<PyIlu>()?;
    m.add_function(wrap_pyfunction!(func_names, m)?)?;
    m.add_function(wrap_pyfunction!(read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(weld, m)?)?;
    m.add_function(wrap_pyfunction!(write_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(parallel_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(delaunay::regular_triangulation, m)?)?;
    #[cfg(feature = "cad")]
    cad::register(m)?;
    Ok(())
}
