"""Mesh files without meshio: Gmsh ``.msh`` and VTK ``.vtk``/``.vtu``.

The readers and writers are written in Rust and work on bytes, so they work
the same way in CPython and in Pyodide. ``Mesh.load`` and ``Mesh.save`` use
:func:`load` and :func:`save`; :mod:`skfemx.io.gmsh` and :mod:`skfemx.io.vtk`
read into and write from plain dicts.
"""

from pathlib import Path

from . import _common, gmsh, vtk

#: scikit-fem's map from its hexahedron vertex order to the VTK/Gmsh order:
#: ``t_file = t[HEX_MAPPING]``; the inverse is used when reading
HEX_MAPPING = [0, 3, 6, 2, 1, 5, 7, 4]
INV_HEX_MAPPING = [0, 4, 3, 1, 7, 5, 2, 6]

_FORMATS = {
    ".msh": "gmsh", ".msh2": "gmsh22", ".msh4": "gmsh", ".vtk": "vtk", ".vtu": "vtu",
}
_ALIASES = {
    "gmsh": "gmsh", "msh": "gmsh", "gmsh4": "gmsh", "gmsh41": "gmsh", "msh41": "gmsh", "msh4": "gmsh",
    "gmsh22": "gmsh22", "gmsh2": "gmsh22", "msh2": "gmsh22", "msh22": "gmsh22",
    "vtk": "vtk", "vtk-ascii": "vtk", "vtk-binary": "vtk", "vtu": "vtu",
}

_UNSUPPORTED_LOAD = ("int_data_to_sets",)


def _format(source, file_format, data=None):
    if file_format is not None:
        f = _ALIASES.get(str(file_format).lower())
        if f is None:
            raise NotImplementedError(f"file format '{file_format}' is not supported: skfemx reads and "
                                      "writes Gmsh (.msh) and VTK (.vtk, .vtu) files")
        return f
    name = getattr(source, "name", source)
    if isinstance(name, (str, Path)):
        suffix = Path(name).suffix.lower()
        if suffix in _FORMATS:
            return _FORMATS[suffix]
        if data is None and suffix:
            raise NotImplementedError(f"'{suffix}' files are not supported: skfemx reads and writes Gmsh "
                                      "(.msh) and VTK (.vtk, .vtu) files")
    if data is not None:
        return _common.sniff(data)
    raise ValueError("cannot tell the file format; pass file_format='gmsh', 'vtk' or 'vtu'")


def load(source, read_data=False, force_meshio_type=None, file_format=None, ignore_orientation=False,
         ignore_interior_facets=False, **kwargs):
    """Read a mesh with its named boundaries and subdomains.

    Parameters
    ----------
    source
        A file name or ``pathlib.Path`` (``.msh``, ``.vtk``, ``.vtu``), bytes
        or a file object; the format of bytes is detected from the content.
    read_data
        Also read the point and cell data of the file into ``Mesh.data``, a
        dict ``{'point_data': {name: array}, 'cell_data': {name: array}}``
        with one row per vertex of ``m.p`` and per element of ``m.t``
        (shape ``(n,)`` or ``(n, ncomp)``). The fields that encode tags
        (``gmsh:physical``, ``CellEntityIds``, ``skfem:s:``/``skfem:b:``/
        ``skfem:p:``) become ``m.boundaries``/``m.subdomains``/``m.paths``
        and are not included. By
        default the data is skipped while parsing and ``Mesh.data`` is
        ``None``.
    force_meshio_type
        Cell type to use (``'triangle'``, ``'quad'``, ``'tetra'``,
        ``'hexahedron'``) when the file has several.
    ignore_orientation
        Drop the facet orientations stored by scikit-fem's encoding.
    ignore_interior_facets
        Keep only boundary facets in the named boundaries.

    Returns the matching subclass (``MeshTri1``, ``MeshQuad1``, ``MeshTet1`` or
    ``MeshHex1``).
    """
    for k in kwargs:
        if k == "out":
            raise TypeError("Mesh.load(out=...) is not supported by skfemx; use Mesh.load(..., read_data=True) "
                            "and Mesh.data['point_data'] / Mesh.data['cell_data']")
        if k in _UNSUPPORTED_LOAD:
            raise NotImplementedError(f"Mesh.load({k}=...) is not supported by skfemx")
        raise TypeError(f"Mesh.load got an unexpected keyword argument '{k}'")
    data, _ = _common.read_bytes(source)
    fmt = _format(source, file_format, data)
    if fmt == "gmsh22":
        fmt = "gmsh"
    if force_meshio_type is not None and force_meshio_type not in _common.MESHIO_TYPES:
        raise NotImplementedError(f"force_meshio_type='{force_meshio_type}' is not supported by skfemx")
    d = _common.read(fmt, data, force_meshio_type, read_data=bool(read_data))
    m = _common.to_mesh(d, read_data=bool(read_data))
    if ignore_orientation or ignore_interior_facets:
        m = _strip(m, ignore_orientation, ignore_interior_facets)
    return m


def _strip(m, no_ori, no_interior):
    import numpy as np
    b = m.boundaries
    oris = {} if no_ori else m.boundary_orientations
    bf = m.boundary_facets() if no_interior else None
    from ..mesh import _Oriented
    new = {}
    for k, v in b.items():
        keep = np.isin(v, bf) if bf is not None else np.ones(len(v), bool)
        new[k] = _Oriented(v[keep], oris[k][keep]) if k in oris else v[keep]
    # quadratic meshes: all nodes of each element (vertices keep their numbers)
    base = type(m)(m.doflocs, m._core.geometry_nodes()) if m._quadratic else type(m)(m.p, m.t)
    base.data = m.data
    base = base.with_boundaries(new)
    if m.subdomains:
        base = base.with_subdomains(m.subdomains)
    if m.dim() == 3 and m.paths:
        base = base.with_paths(m.paths)
    return base


def save(mesh, filename, point_data=None, cell_data=None, file_format=None, binary=None, ascii=None,
         compress=None, compression=None, encode_cell_data=True, encode_point_data=False, **kwargs):
    """Write a mesh and fields; the format follows the file extension.

    * ``.msh``: MSH 4.1 ASCII (``.msh2`` or ``file_format='gmsh22'``: MSH 2.2);
      ``binary=True`` for binary. Subdomains, boundaries and paths become
      physical groups.
    * ``.vtu``: base64-encoded binary (``ascii=True`` for text,
      ``compress=True`` or ``compression='zlib'`` for zlib).
    * ``.vtk``: legacy ASCII (``binary=True`` for binary).

    In VTK files the tags are stored as scikit-fem's cell data encoding
    (``encode_cell_data=True``), so scikit-fem reads them back. ``point_data``
    values have one row per vertex (or are ``(basis, x)`` pairs of P1/Q1
    bases; for P2/Q2 only the vertex values are written), ``cell_data`` one
    row per element.
    """
    if encode_point_data:
        raise NotImplementedError("encode_point_data=True is not supported by skfemx")
    for k in kwargs:
        raise TypeError(f"Mesh.save got an unexpected keyword argument '{k}'")
    fmt = _format(filename, file_format)
    if compression not in (None, "zlib", False):
        raise NotImplementedError(f"compression='{compression}' is not supported; use 'zlib'")
    compress = bool(compress) or compression == "zlib"
    if fmt in ("gmsh", "gmsh22"):
        return gmsh.write(filename, mesh, point_data, cell_data, version="2.2" if fmt == "gmsh22" else "4.1",
                          binary=bool(binary))
    if fmt == "vtu":
        b = (not ascii) if binary is None else bool(binary)
        return vtk.write(filename, mesh, point_data, cell_data, format="vtu", binary=b, compress=compress,
                         encode_cell_data=encode_cell_data)
    return vtk.write(filename, mesh, point_data, cell_data, format="vtk", binary=bool(binary),
                     encode_cell_data=encode_cell_data)


__all__ = ["load", "save", "gmsh", "vtk", "HEX_MAPPING", "INV_HEX_MAPPING"]
