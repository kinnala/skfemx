"""VTK .vtk/.vtu reader and writer (Rust), without meshio."""

import base64
import os
import struct
import warnings
import zlib

import numpy as np
import pytest

from skfemx import (Basis, ElementQuad1, ElementTetP1, ElementTriP1, ElementTriP2, ElementVector,
                    Mesh, MeshHex, MeshQuad, MeshTet, MeshTri)
from skfemx.io import vtk as iovtk

DATA = os.path.join(os.path.dirname(__file__), "data")
CLASSES = {"tri": MeshTri, "quad": MeshQuad, "tet": MeshTet, "hex": MeshHex}
VARIANTS = {
    "vtu-binary": ("m.vtu", {}),
    "vtu-ascii": ("m.vtu", {"ascii": True}),
    "vtu-zlib": ("m.vtu", {"compress": True}),
    "vtk-ascii": ("m.vtk", {}),
    "vtk-binary": ("m.vtk", {"binary": True}),
}


def _tagged(cls, nref=1):
    if cls is MeshTri:
        m = cls.init_sqsymmetric()
    elif cls is MeshQuad:
        m = cls.init_tensor(np.linspace(0, 1, 3), np.linspace(0, 1, 3))
    else:
        m = cls.init_tensor(*(np.linspace(0, 1, 3),) * 3)
    m = m.refined(nref).with_defaults()
    m = m.with_subdomains({"lower": lambda x: x[1] < 0.5, "all": lambda x: x[0] > -1})
    return m.with_boundaries({"middle": lambda x: np.abs(x[0] - 0.5) < 1e-12}, boundaries_only=False)


def _same(a, b):
    assert type(a) is type(b)
    assert np.allclose(a.p, b.p)
    assert np.array_equal(a.t, b.t)
    assert a.boundaries.keys() == b.boundaries.keys()
    for k in a.boundaries:
        assert np.array_equal(a.boundaries[k], b.boundaries[k]), k
    assert a.subdomains.keys() == b.subdomains.keys()
    for k in a.subdomains:
        assert np.array_equal(a.subdomains[k], b.subdomains[k]), k


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_roundtrip(kind, variant, tmp_path):
    m = _tagged(CLASSES[kind])
    fname, kw = VARIANTS[variant]
    u = np.sin(m.p[0])
    v = m.p.T * 2.0
    c = np.arange(m.nelements, dtype=float) / 3
    ci = np.arange(m.nelements) % 3
    f = tmp_path / fname
    m.save(f, point_data={"u": u, "v": v}, cell_data={"c": c, "ci": ci}, **kw)
    m2 = Mesh.load(f)
    _same(m, m2)
    # the interior boundary is one-sided after the round trip
    assert "middle" in m2.boundary_orientations
    d = iovtk.read(f)
    assert np.allclose(d["point_data"]["u"], u)
    assert np.allclose(d["point_data"]["v"][:, : m.dim()], v)
    assert np.allclose(d["cell_data"]["c"], c)
    assert np.array_equal(d["cell_data"]["ci"], ci) and d["cell_data"]["ci"].dtype.kind == "i"
    assert not any(k.startswith("skfem:") for k in d["cell_data"])
    # bytes in, bytes out
    buf = iovtk.write(None, m, format=fname[-3:], **kw)
    _same(m, Mesh.load(buf))


def test_orientation_roundtrip(tmp_path):
    m = _tagged(MeshTri, 1)
    mid = m.boundaries["middle"]
    f2t = m.f2t[:, mid]
    # choose the element on the right of x = 0.5 as inside
    xr = m.p[0, m.t[:, f2t[1]]].mean(axis=0) > 0.5
    ori = np.where(xr, 1, 0)
    from skfemx.mesh import _Oriented
    m = type(m)(m.p, m.t).with_boundaries({"middle": _Oriented(mid, ori)})
    f = tmp_path / "o.vtu"
    m.save(f)
    m2 = Mesh.load(f)
    inside = m2.f2t[m2.boundary_orientations["middle"], m2.boundaries["middle"]]
    assert np.all(m2.p[0, m2.t[:, inside]].mean(axis=0) > 0.5)
    # carried through refinement
    r = m2.refined(1)
    ins = r.f2t[r.boundary_orientations["middle"], r.boundaries["middle"]]
    assert np.all(r.p[0, r.t[:, ins]].mean(axis=0) > 0.5)


def test_dof_vectors_as_point_data(tmp_path):
    m = MeshTri().refined(2)
    b1 = Basis(m, ElementTriP1())
    bv = Basis(m, ElementVector(ElementTriP1()))
    b2 = Basis(m, ElementTriP2())
    x = m.p[0] + 2 * m.p[1]
    xv = np.zeros(bv.N)
    xv[0::2], xv[1::2] = m.p[0], m.p[1]  # interleaved components
    x2 = b2.doflocs[0] ** 2
    f = tmp_path / "f.vtu"
    m.save(f, point_data={"p1": x, "vec": xv, "p2": (b2, x2), "vec2": (bv, xv)})
    d = iovtk.read(f)
    assert np.allclose(d["point_data"]["p1"], x)
    assert np.allclose(d["point_data"]["vec"][:, :2], m.p.T)
    assert np.allclose(d["point_data"]["vec2"][:, :2], m.p.T)
    assert np.allclose(d["point_data"]["p2"], m.p[0] ** 2)
    with pytest.raises(ValueError, match="rows"):
        m.save(tmp_path / "g.vtu", point_data={"bad": x2})


def _vtu_appended(encoding, compressed=False, header="UInt32"):
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4")
    arrays = [p.tobytes(), np.array([0, 1, 2, 0, 2, 3], "<i4").tobytes(),
              np.array([3, 6], "<i4").tobytes(), np.array([5, 5], "u1").tobytes(),
              np.array([2.5, 3.5], "<f8").tobytes()]
    hdr = "<u4" if header == "UInt32" else "<u8"
    blobs = []
    for a in arrays:
        if compressed:
            c = zlib.compress(a)
            h = np.array([1, len(a), len(a), len(c)], hdr).tobytes()
            blobs.append((h, c))
        else:
            blobs.append((np.array([len(a)], hdr).tobytes(), a))
    data, offs = b"", []
    for h, a in blobs:
        offs.append(len(data))
        data += base64.b64encode(h) + base64.b64encode(a) if encoding == "base64" else h + a
    comp = ' compressor="vtkZLibDataCompressor"' if compressed else ""
    xml = (f'<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" '
           f'header_type="{header}"{comp}>\n<UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="2">\n'
           f'<Points><DataArray type="Float32" NumberOfComponents="3" format="appended" offset="{offs[0]}"/></Points>\n'
           f'<Cells><DataArray type="Int32" Name="connectivity" format="appended" offset="{offs[1]}"/>\n'
           f'<DataArray type="Int32" Name="offsets" format="appended" offset="{offs[2]}"/>\n'
           f'<DataArray type="UInt8" Name="types" format="appended" offset="{offs[3]}"/></Cells>\n'
           f'<CellData><DataArray type="Float64" Name="c" format="appended" offset="{offs[4]}"/></CellData>\n'
           f'</Piece></UnstructuredGrid>\n<AppendedData encoding="{encoding}">\n_')
    return xml.encode() + data + b"\n</AppendedData>\n</VTKFile>\n"


@pytest.mark.parametrize("encoding", ["raw", "base64"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("header", ["UInt32", "UInt64"])
def test_vtu_appended(encoding, compressed, header):
    d = iovtk.read(_vtu_appended(encoding, compressed, header))
    assert d["cell_type"] == "tri"
    assert np.allclose(d["p"], [[0, 1, 1, 0], [0, 0, 1, 1]])
    assert np.array_equal(d["t"], [[0, 0], [1, 2], [2, 3]])
    assert np.allclose(d["cell_data"]["c"], [2.5, 3.5])


def test_legacy_51_layout_and_scalars():
    s = b"""# vtk DataFile Version 5.1
t
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 4 float
0 0 0 1 0 0 1 1 0 0 1 0
METADATA
INFORMATION 0

CELLS 4 7
OFFSETS vtktypeint64
0 3 6 7
CONNECTIVITY vtktypeint64
0 1 2 0 2 3 0
CELL_TYPES 3
5 5 1
CELL_DATA 3
SCALARS gmsh:physical int 1
LOOKUP_TABLE default
7 7 0
POINT_DATA 4
SCALARS u double
LOOKUP_TABLE default
1 2 3 4
VECTORS w float
1 0 0 0 1 0 0 0 1 1 1 1
"""
    m = Mesh.load(s)
    assert type(m) is MeshTri and m.nelements == 2
    assert np.array_equal(m.subdomains["7"], [0, 1])
    d = iovtk.read(s)
    assert np.allclose(d["point_data"]["u"], [1, 2, 3, 4])
    assert d["point_data"]["w"].shape == (4, 3)


def test_legacy_51_binary():
    be = lambda fmt, *v: struct.pack(">" + fmt * len(v), *v)  # noqa: E731
    s = (b"# vtk DataFile Version 5.1\nt\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS 4 float\n"
         + be("f", 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0) + b"\nCELLS 3 6\nOFFSETS vtktypeint64\n" + be("q", 0, 3, 6)
         + b"\nCONNECTIVITY vtktypeint64\n" + be("q", 0, 1, 2, 0, 2, 3) + b"\nCELL_TYPES 2\n" + be("i", 5, 5)
         + b"\nCELL_DATA 2\nFIELD FieldData 1\nskfem:s:a 1 2 int\n" + be("i", 0, 1) + b"\n")
    m = Mesh.load(s)
    assert np.array_equal(m.t, [[0, 0], [1, 2], [2, 3]])
    assert np.array_equal(m.subdomains["a"], [1])


def test_quadratic_vtk():
    """VTK quadratic triangles make a MeshTri2; serendipity quadrilaterals
    (type 23) are read as their corners, with a warning."""
    s = (b"# vtk DataFile Version 4.2\nt\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 6 double\n"
         b"0 0 0 1 0 0 0 1 0 .5 0 0 .5 .5 0 0 .5 0\nCELLS 1 7\n6 0 1 2 3 4 5\nCELL_TYPES 1\n22\n")
    m = Mesh.load(s)
    assert type(m).__name__ == "MeshTri2" and m.nvertices == 3 and m.nelements == 1
    assert m.doflocs.shape == (2, 6)
    s8 = (b"# vtk DataFile Version 4.2\nt\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 8 double\n"
          b"0 0 0 1 0 0 1 1 0 0 1 0 .5 0 0 1 .5 0 .5 1 0 0 .5 0\nCELLS 1 9\n8 0 1 2 3 4 5 6 7\nCELL_TYPES 1\n23\n")
    with pytest.warns(UserWarning, match="corner nodes"):
        m = Mesh.load(s8)
    assert type(m).__name__ == "MeshQuad1" and m.nvertices == 4 and m.nelements == 1


def test_errors():
    with pytest.raises(ValueError, match="UNSTRUCTURED_GRID"):
        iovtk.read(b"# vtk DataFile Version 4.2\nt\nASCII\nDATASET POLYDATA\n")
    with pytest.raises(ValueError, match="mixed"):
        Mesh.load(b"# vtk DataFile Version 4.2\nt\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 5 double\n"
                  b"0 0 0 1 0 0 1 1 0 0 1 0 2 0 0\nCELLS 2 9\n4 0 1 2 3\n3 1 4 2\nCELL_TYPES 2\n9 5\n")
    m = MeshTri()
    with pytest.raises(ValueError):
        m.save("x.vtu", cell_data={"c": np.zeros(3)})


# --- meshio and scikit-fem ---------------------------------------------------

MESHIO_VARIANTS = [
    ("vtu", {"binary": False}), ("vtu", {"binary": True, "compression": None}),
    ("vtu", {"binary": True, "compression": "zlib"}), ("vtu", {"binary": True, "compression": "lzma"}),
    ("vtk", {"binary": False}), ("vtk", {"binary": True}),
]


@pytest.mark.parametrize("kind", ["tri", "hex"])
@pytest.mark.parametrize("fmt,kw", MESHIO_VARIANTS)
def test_read_meshio_files(kind, fmt, kw, tmp_path):
    meshio = pytest.importorskip("meshio")
    m = _tagged(CLASSES[kind], 1)
    from skfemx.io import HEX_MAPPING
    t = m.t.T if kind != "hex" else m.t[HEX_MAPPING].T
    pts = np.vstack([m.p, np.zeros((3 - m.dim(), m.nvertices))]).T
    mm = meshio.Mesh(pts, {("triangle" if kind == "tri" else "hexahedron"): t},
                     point_data={"u": m.p[0], "v": pts}, cell_data={"c": [np.arange(m.nelements) * 1.5]})
    f = str(tmp_path / f"a.{fmt}")
    meshio.write(f, mm, **kw)
    if kw.get("compression") == "lzma":
        with pytest.raises(ValueError, match="compressor"):
            Mesh.load(f)
        return
    d = iovtk.read(f)
    assert np.allclose(d["p"], m.p) and np.array_equal(d["t"], m.t)
    assert np.allclose(d["point_data"]["u"], m.p[0])
    assert np.allclose(d["point_data"]["v"], pts)
    assert np.allclose(d["cell_data"]["c"], np.arange(m.nelements) * 1.5)


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_meshio_reads_skfemx_files(kind, variant, tmp_path):
    meshio = pytest.importorskip("meshio")
    m = _tagged(CLASSES[kind], 1)
    fname, kw = VARIANTS[variant]
    f = str(tmp_path / fname)
    m.save(f, point_data={"u": m.p[0]}, cell_data={"c": np.arange(m.nelements) * 0.5}, **kw)
    mm = meshio.read(f)
    from skfemx.io import HEX_MAPPING
    t = m.t.T if kind != "hex" else m.t[HEX_MAPPING].T
    assert np.allclose(mm.points[:, : m.dim()], m.p.T)
    assert np.array_equal(mm.cells[0].data, t)
    assert np.allclose(mm.point_data["u"], m.p[0])
    assert np.allclose(mm.cell_data["c"][0], np.arange(m.nelements) * 0.5)


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
@pytest.mark.parametrize("suffix", ["vtu", "vtk"])
def test_skfem_roundtrip_both_ways(kind, suffix, tmp_path):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    m = _tagged(CLASSES[kind], 1)
    f = str(tmp_path / f"x.{suffix}")
    m.save(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = skfem.Mesh.load(f)
    assert np.allclose(sm.p, m.p)
    if kind == "tri":
        assert np.array_equal(np.sort(sm.t, axis=0), np.sort(m.t, axis=0))
    else:
        assert np.array_equal(sm.t, m.t)

    def fs(facets, ix):
        return {tuple(sorted(c)) for c in np.asarray(facets)[:, np.asarray(ix)].T}

    for k, v in m.boundaries.items():
        assert fs(sm.facets, sm.boundaries[k]) == fs(m.facets, v), k
    for k, v in m.subdomains.items():
        assert np.array_equal(np.sort(sm.subdomains[k]), v), k
    # and back: scikit-fem writes, skfemx reads
    f2 = str(tmp_path / f"y.{suffix}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm.save(f2, point_data={"u": sm.p[0]})
    m2 = Mesh.load(f2)
    assert np.allclose(m2.p, sm.p) and np.array_equal(m2.t, sm.t)
    for k, v in sm.boundaries.items():
        assert fs(sm.facets, v) == fs(m2.facets, m2.boundaries[k]), k
    for k, v in sm.subdomains.items():
        assert np.array_equal(np.sort(v), m2.subdomains[k]), k
    assert np.allclose(iovtk.read(f2)["point_data"]["u"], sm.p[0])


def test_skfem_oriented_boundary(tmp_path):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    from skfem.generic_utils import OrientedBoundary
    sm = skfem.MeshTri.init_sqsymmetric().refined(1)
    ix = sm.facets_satisfying(lambda x: np.abs(x[0] - 0.5) < 1e-12)
    right = sm.p[0, sm.t[:, sm.f2t[1, ix]]].mean(axis=0) > 0.5
    sm = sm.with_boundaries({"mid": OrientedBoundary(ix, right.astype(int))})
    f = str(tmp_path / "o.vtu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm.save(f)
    m = Mesh.load(f)
    inside = m.f2t[m.boundary_orientations["mid"], m.boundaries["mid"]]
    assert np.all(m.p[0, m.t[:, inside]].mean(axis=0) > 0.5)
    # skfemx -> scikit-fem keeps the inside element
    back = m.to_skfem()
    ins = back.f2t[back.boundaries["mid"].ori, back.boundaries["mid"]]
    assert np.all(back.p[0, back.t[:, ins]].mean(axis=0) > 0.5)


def test_troublesome_vtk_vs_skfem():
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    f = os.path.join(DATA, "skfem", "troublesome_mesh.vtk")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = skfem.Mesh.load(f)
    m = Mesh.load(f)
    used = np.unique(sm.t)
    assert np.allclose(sm.p[:, used], m.p)
    remap = -np.ones(sm.p.shape[1], dtype=np.int64)
    remap[used] = np.arange(len(used))
    st = remap[sm.t]
    if type(m) is MeshTri:
        assert np.array_equal(np.sort(st, axis=0), np.sort(m.t, axis=0))
    else:
        assert np.array_equal(st, m.t)
