"""Shared helpers of the mesh file readers and writers (Rust core)."""

import io as _io
import os
import warnings
from pathlib import Path

import numpy as np

from .. import _core

# scikit-fem / meshio cell type names
MESHIO_TYPES = {"line": "line", "triangle": "tri", "quad": "quad", "tetra": "tet", "hexahedron": "hex",
                "triangle6": "tri", "quad9": "quad", "tetra10": "tet", "hexahedron27": "hex"}


def read_bytes(source):
    """(bytes, suffix or None) from a file name, path, bytes or file object."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source), None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        return path.read_bytes(), path.suffix.lower()
    if hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        name = getattr(source, "name", None)
        return bytes(data), (Path(name).suffix.lower() if isinstance(name, str) else None)
    raise TypeError(f"cannot read a mesh from {type(source).__name__}")


def sniff(data):
    """Format of a mesh file from its first bytes."""
    head = data[:512].lstrip()
    if head.startswith(b"$MeshFormat") or head.startswith(b"$Comments"):
        return "gmsh"
    if head.startswith(b"# vtk DataFile"):
        return "vtk"
    if head.startswith(b"<?xml") or head.startswith(b"<VTKFile"):
        return "vtu"
    raise ValueError("unknown mesh file format; use a .msh, .vtk or .vtu file or pass file_format=")


def read(fmt, source, cell_type=None, read_data=True):
    """Read with the Rust reader and return the raw dict (warnings issued)."""
    data, _ = read_bytes(source)
    if cell_type is not None and cell_type in MESHIO_TYPES:
        cell_type = MESHIO_TYPES[cell_type]
    d = _core.read_mesh(fmt, data, cell_type, read_data)
    for w in d.pop("warnings"):
        warnings.warn(w, stacklevel=3)
    return d


def public(d):
    """The plain dict returned by ``skfemx.io.*.read``."""
    return {k: v for k, v in d.items() if k != "mesh"}


def mesh_data(d):
    """``Mesh.data``: the point and cell data of a raw dict."""
    return {"point_data": dict(d.get("point_data") or {}), "cell_data": dict(d.get("cell_data") or {})}


def to_mesh(d, read_data=False):
    """A skfemx Mesh from a raw dict (reusing the Rust mesh if present).

    With ``read_data``, ``Mesh.data`` holds the point and cell data of ``d``.
    """
    m = _to_mesh(d)
    if read_data:
        m.data = mesh_data(d)
    return m


def _to_mesh(d):
    from .. import mesh as M
    if d.get("quadratic"):
        cls = {"tri": M.MeshTri2, "quad": M.MeshQuad2, "tet": M.MeshTet2, "hex": M.MeshHex2}[d["cell_type"]]
    else:
        cls = {"line": M.MeshLine1, "tri": M.MeshTri1, "quad": M.MeshQuad1, "tet": M.MeshTet1,
               "hex": M.MeshHex1}[d["cell_type"]]
    if "mesh" in d:
        rs = d["mesh"]
        m = cls(_source=lambda: rs, _gdim=rs.gdim)
        m._rs_base = rs
        return m
    m = cls(d["p"], d["t"])
    if d.get("boundaries"):
        oris = d.get("orientations") or {}
        from ..mesh import _Oriented
        m = m.with_boundaries({k: (_Oriented(v, oris[k]) if k in oris else np.asarray(v))
                               for k, v in d["boundaries"].items()})
    if d.get("subdomains"):
        m = m.with_subdomains({k: np.asarray(v) for k, v in d["subdomains"].items()})
    if d.get("paths"):
        oris = d.get("path_orientations") or {}
        from ..mesh import _Oriented
        m = m.with_paths({k: (_Oriented(v, oris[k]) if k in oris else np.asarray(v))
                          for k, v in d["paths"].items()})
    return m


def as_mesh(obj):
    """Accept a skfemx Mesh or a plain dict with p, t, cell_type and tags."""
    from ..mesh import Mesh
    if isinstance(obj, Mesh):
        return obj
    if isinstance(obj, dict):
        return to_mesh({k: v for k, v in obj.items() if k != "mesh"})
    raise TypeError("expected a skfemx Mesh or a dict with 'p', 't' and 'cell_type'")


def _basis_vertex_values(basis, x, nv):
    elem = basis.elem
    from ..element import ElementComposite, ElementVector
    if isinstance(elem, ElementComposite):
        raise ValueError("split composite solutions first, e.g. with basis.split(x)")
    k = elem.vdim if isinstance(elem, ElementVector) else 1
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] != basis.N:
        raise ValueError(f"the array has {x.shape[0]} entries but the basis has {basis.N} DOFs")
    # vertex dofs come first, the components of a vector element interleaved;
    # for P2/Q2 only the vertex values are kept
    v = x[: nv * k]
    return v.reshape(nv, k) if k > 1 else v


def fields(data, n, nv, what, mesh_dim):
    """[(name, (n, k) float array, is_int)] from a dict of fields."""
    out = []
    for name, v in (data or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and hasattr(v[0], "elem"):
            a = _basis_vertex_values(v[0], v[1], nv)
        elif isinstance(v, list) and len(v) == 1:
            a = np.asarray(v[0])  # meshio-style cell data: one block
        else:
            a = np.asarray(v)
        if hasattr(v, "basis") and hasattr(v, "x"):
            a = _basis_vertex_values(v.basis, v.x, nv)
        if a.ndim == 1 and a.shape[0] != n and a.shape[0] == n * mesh_dim and what == "point":
            a = a.reshape(n, mesh_dim)  # vector P1/Q1 dofs (interleaved)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim != 2 or a.shape[0] != n:
            hint = " (pass (basis, x) to save the vertex values of a DOF vector)" if what == "point" else ""
            raise ValueError(f"{what} data '{name}' must have {n} rows, got shape {np.shape(v)}{hint}")
        is_int = np.issubdtype(a.dtype, np.integer) or a.dtype == bool
        out.append((str(name), np.ascontiguousarray(a, dtype=np.float64), bool(is_int)))
    return out


def write(fmt, mesh, point_data=None, cell_data=None, binary=False, compress=False, skfem_tags=True):
    mesh = as_mesh(mesh)
    # quadratic meshes are written with all their nodes as points
    npts = mesh.doflocs.shape[1] if getattr(mesh, "_quadratic", False) else mesh.nvertices
    pd = fields(point_data, npts, npts, "point", mesh.gdim())
    cd = fields(cell_data, mesh.nelements, mesh.nvertices, "cell", mesh.gdim())
    return _core.write_mesh(fmt, mesh._core, pd, cd, binary, compress, skfem_tags)


def output(buf, filename):
    if filename is None:
        return buf
    if hasattr(filename, "write"):
        try:
            filename.write(buf)
        except TypeError:
            filename.write(buf.decode("latin-1"))
        return None
    Path(filename).write_bytes(buf)
    return None


__all__ = ["read_bytes", "sniff", "read", "public", "to_mesh", "write", "output", "_io"]
