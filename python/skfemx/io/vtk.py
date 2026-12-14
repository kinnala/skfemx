"""VTK files: legacy ``.vtk`` (ASCII/BINARY) and XML ``.vtu`` (ascii,
base64 binary, appended raw/base64, zlib-compressed), read and written by the
Rust core.

Named boundaries, subdomains and paths are written as scikit-fem's integer
cell data (``skfem:b:<name>``, ``skfem:s:<name>``, ``skfem:p:<name>``; the
direction of oriented paths is not stored) so that scikit-fem reads them;
``gmsh:physical`` / ``CellEntityIds`` and the scikit-fem encoding are
recognized when reading.
"""

from . import _common


def read(source, cell_type=None, format=None):
    """Read a ``.vtk`` or ``.vtu`` file into a dict (see ``skfemx.io.gmsh``)."""
    return _common.public(_read(source, cell_type, format))


def load(source, cell_type=None, format=None, read_data=False):
    """Read a ``.vtk`` or ``.vtu`` file into a skfemx mesh (``read_data``: see ``Mesh.load``)."""
    return _common.to_mesh(_read(source, cell_type, format, read_data), read_data=read_data)


def _read(source, cell_type, format, read_data=True):
    data, suffix = _common.read_bytes(source)
    fmt = format or {".vtk": "vtk", ".vtu": "vtu"}.get(suffix) or _common.sniff(data)
    return _common.read(fmt, data, cell_type, read_data=read_data)


def write(filename, mesh, point_data=None, cell_data=None, format=None, binary=None, ascii=False,
          compress=False, encode_cell_data=True):
    """Write a mesh (skfemx ``Mesh`` or dict) and fields.

    ``format`` is ``"vtu"`` (default, unless ``filename`` ends with ``.vtk``)
    or ``"vtk"``. ``.vtu`` is written base64-binary by default (``ascii=True``
    for text, ``compress=True`` for zlib); legacy ``.vtk`` as ASCII unless
    ``binary=True``. With ``filename=None`` the bytes are returned.
    """
    if format is None:
        name = str(getattr(filename, "name", filename) or "")
        format = "vtk" if name.lower().endswith(".vtk") else "vtu"
    if format == "vtu":
        b = (not ascii) if binary is None else bool(binary)
        if compress and not b:
            raise ValueError("compress=True needs binary output (not ascii=True)")
    elif format == "vtk":
        b = bool(binary)
    else:
        raise ValueError(f"unknown VTK format '{format}': use 'vtu' or 'vtk'")
    buf = _common.write(format, mesh, point_data, cell_data, binary=b, compress=compress,
                        skfem_tags=encode_cell_data)
    return _common.output(buf, filename)
