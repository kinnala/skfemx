"""Gmsh ``.msh`` files (MSH 2.2 and 4.1, ASCII and binary), read and
written by the Rust core.

``read`` returns a plain dict with ``p``, ``t``, ``cell_type``,
``boundaries``, ``subdomains``, ``orientations``, ``paths``,
``path_orientations``, ``point_data`` and ``cell_data``; ``write`` accepts a
skfemx mesh or such a dict. In 3D meshes, physical groups of line elements
are read as paths (unoriented).
"""

from . import _common


def read(source, cell_type=None):
    """Read a ``.msh`` file (name, path, bytes or file object) into a dict."""
    return _common.public(_common.read("gmsh", source, cell_type))


def load(source, cell_type=None, read_data=False):
    """Read a ``.msh`` file into a skfemx mesh (``read_data``: see ``Mesh.load``)."""
    return _common.to_mesh(_common.read("gmsh", source, cell_type, read_data=read_data), read_data=read_data)


def write(filename, mesh, point_data=None, cell_data=None, version="4.1", binary=False):
    """Write a mesh (skfemx ``Mesh`` or dict) as MSH 4.1 (default) or 2.2.

    Subdomains become physical groups of cells, boundaries physical groups
    of facet elements and paths (3D) physical groups of line elements, with
    ``$PhysicalNames``. Fields are written as
    ``$NodeData`` / ``$ElementData``. With ``filename=None`` the bytes are
    returned.
    """
    v = str(version)
    if v in ("4.1", "4", "msh41", "msh4"):
        fmt = "msh41"
    elif v in ("2.2", "2", "msh22", "msh2"):
        fmt = "msh22"
    else:
        raise ValueError(f"unsupported MSH version '{version}': use '4.1' or '2.2'")
    buf = _common.write(fmt, mesh, point_data, cell_data, binary=binary)
    return _common.output(buf, filename)
