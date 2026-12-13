"""Gmsh .msh reader and writer (Rust), without meshio."""

import glob
import os
import struct
import warnings

import numpy as np
import pytest

from skfemx import Mesh, MeshHex, MeshQuad, MeshTet, MeshTri
from skfemx.io import gmsh as iogmsh

DATA = os.path.join(os.path.dirname(__file__), "data")
FIXTURES = sorted(glob.glob(os.path.join(DATA, "*_p1_*.msh")))
SKFEM_MESHES = sorted(glob.glob(os.path.join(DATA, "skfem", "*.msh")))
CLASSES = {"tri": MeshTri, "quad": MeshQuad, "tet": MeshTet, "hex": MeshHex}


def _tagged(cls, nref=1):
    if cls is MeshTri:
        m = cls.init_sqsymmetric()
    elif cls is MeshQuad:
        m = cls.init_tensor(np.linspace(0, 1, 3), np.linspace(0, 1, 3))
    else:
        m = cls.init_tensor(*(np.linspace(0, 1, 3),) * 3)
    m = m.refined(nref).with_defaults()
    m = m.with_subdomains({"lower": lambda x: x[1] < 0.5, "all": lambda x: x[0] > -1})
    # an interior boundary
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
@pytest.mark.parametrize("version", ["4.1", "2.2"])
@pytest.mark.parametrize("binary", [False, True])
def test_roundtrip(kind, version, binary, tmp_path):
    m = _tagged(CLASSES[kind])
    assert len(m.boundaries["middle"]) > 0
    f = tmp_path / ("m.msh" if version == "4.1" else "m.msh2")
    m.save(f, binary=binary)
    head = f.read_bytes()[:40]
    assert (b"4.1" if version == "4.1" else b"2.2") in head
    _same(m, Mesh.load(f))
    # via bytes and the dict API
    buf = iogmsh.write(None, m, version=version, binary=binary)
    d = iogmsh.read(buf)
    assert d["cell_type"] == kind and np.array_equal(d["t"], m.t)
    _same(m, Mesh.load(buf))


def test_roundtrip_refined_and_fields(tmp_path):
    m = _tagged(MeshTet, 2)
    u = m.p[0] ** 2
    v = m.p.T.copy()
    c = np.arange(m.nelements, dtype=float)
    f = tmp_path / "m.msh"
    m.save(f, point_data={"u": u, "v": v}, cell_data={"c": c})
    d = iogmsh.read(f)
    assert np.allclose(d["point_data"]["u"], u)
    assert np.allclose(d["point_data"]["v"], v)
    assert np.allclose(d["cell_data"]["c"], c)
    r = Mesh.load(f).refined(1)
    assert len(r.boundaries["left"]) == 4 * len(m.boundaries["left"])
    assert len(r.subdomains["lower"]) == 8 * len(m.subdomains["lower"])


@pytest.mark.parametrize("f", FIXTURES, ids=os.path.basename)
def test_fixtures(f):
    m = Mesh.load(f)
    kind = os.path.basename(f).split("_")[0]
    assert type(m) is CLASSES[kind]
    names = {"left", "right", "top", "bottom", "middle"}
    if m.dim() == 3:
        names |= {"front", "back"}
    assert set(m.boundaries) == names
    assert set(m.subdomains) == ({"left_half", "11"} if m.dim() == 2 else {"left_half", "right_half"})
    assert sum(len(v) for v in m.subdomains.values()) == m.nelements
    # the named sides lie where they should
    for name, (d, val) in {"left": (0, 0.0), "right": (0, 1.0), "middle": (0, 0.5)}.items():
        mid = m.p[:, m.facets[:, m.boundaries[name]]].mean(axis=1)
        assert np.allclose(mid[d], val)
    assert np.all(np.isin(m.boundaries["left"], m.boundary_facets()))
    # all four encodings of the same mesh agree
    for other in glob.glob(f.replace("_v22_", "_v*_").replace("_v41_", "_v*_").replace("_ascii", "_*").replace("_bin", "_*")):
        _same(m, Mesh.load(other))


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
def test_second_order_fixtures(kind):
    """tri6/quad9/tet10/hex27 files load as quadratic meshes whose linear
    mesh is the first-order fixture."""
    import warnings
    lin = Mesh.load(os.path.join(DATA, f"{kind}_p1_v41_ascii.msh"))
    for v in ("22", "41"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = Mesh.load(os.path.join(DATA, f"{kind}_p2_v{v}_ascii.msh"))
        assert type(m).__name__ == f"Mesh{kind.capitalize()}2"
        assert m.doflocs.shape[1] > m.nvertices
        _same(lin, m.to_linear())


def test_hex_orientation_matches_skfem_convention():
    m = Mesh.load(os.path.join(DATA, "hex_p1_v41_bin.msh"))
    from skfemx import Basis, ElementHex1, Functional
    vol = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(Basis(m, ElementHex1()))
    assert abs(float(vol) - 1.0) < 1e-12
    # same orientation as init_tensor (no warning issued)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Mesh.load(os.path.join(DATA, "hex_p1_v22_ascii.msh"))
        MeshHex().refined(1).save(os.path.join(DATA, "..", "..", ".tmp_hex.msh")) if False else None


def _binary41(dsize, big):
    """A tiny MSH 4.1 binary file (two triangles, a tagged edge) by hand."""
    e = ">" if big else "<"
    st = "I" if dsize == 4 else "Q"
    out = bytearray(b"$MeshFormat\n4.1 1 %d\n" % dsize)
    out += struct.pack(e + "i", 1) + b"\n$EndMeshFormat\n"
    out += b'$PhysicalNames\n2\n1 5 "edge"\n2 6 "dom"\n$EndPhysicalNames\n'
    out += b"$Entities\n" + struct.pack(e + st * 4, 0, 1, 1, 0)
    out += struct.pack(e + "i6d", 1, 0, 0, 0, 1, 0, 0) + struct.pack(e + st + "i" + st, 1, 5, 0)
    out += struct.pack(e + "i6d", 1, 0, 0, 0, 1, 1, 0) + struct.pack(e + st + "i" + st, 1, 6, 0)
    out += b"\n$EndEntities\n$Nodes\n" + struct.pack(e + st * 4, 1, 4, 10, 40)
    out += struct.pack(e + "iii" + st, 2, 1, 0, 4) + struct.pack(e + st * 4, 10, 20, 30, 40)
    out += struct.pack(e + "12d", 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0)
    out += b"\n$EndNodes\n$Elements\n" + struct.pack(e + st * 4, 2, 3, 1, 3)
    out += struct.pack(e + "iii" + st, 1, 1, 1, 1) + struct.pack(e + st * 3, 1, 10, 20)
    out += struct.pack(e + "iii" + st, 2, 1, 2, 2) + struct.pack(e + st * 8, 2, 10, 20, 30, 3, 10, 30, 40)
    out += b"\n$EndElements\n$Unknown\nwhatever\n$EndUnknown\n"
    return bytes(out)


@pytest.mark.parametrize("dsize", [4, 8])
@pytest.mark.parametrize("big", [False, True])
def test_binary41_data_size_and_endianness(dsize, big):
    m = Mesh.load(_binary41(dsize, big))
    assert type(m) is MeshTri
    assert np.allclose(m.p, [[0, 1, 1, 0], [0, 0, 1, 1]])
    assert np.array_equal(m.t, [[0, 0], [1, 2], [2, 3]])
    assert np.array_equal(m.subdomains["dom"], [0, 1])
    f = m.boundaries["edge"]
    assert len(f) == 1 and sorted(m.facets[:, f[0]]) == [0, 1]


def test_errors():
    with pytest.raises(ValueError, match="mixed"):
        Mesh.load(os.path.join(DATA, "skfem", "mixedtriquad.msh"))
    with pytest.raises(ValueError, match="not supported"):
        Mesh.load(b"$MeshFormat\n3.0 0 8\n$EndMeshFormat\n")
    with pytest.raises(ValueError, match="not supported"):
        Mesh.load(b"$MeshFormat\n4.0 0 8\n$EndMeshFormat\n")
    nonplanar = (b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n3\n1 0 0 0\n2 1 0 0.5\n3 0 1 0\n$EndNodes\n"
                 b"$Elements\n1\n1 2 2 0 1 1 2 3\n$EndElements\n")
    # nonzero z: a surface in 3D
    m = Mesh.load(nonplanar)
    assert type(m) is MeshTri and m.p.shape == (3, 3) and m.gdim() == 3
    m = Mesh.load(nonplanar.replace(b"0 0.5", b"0 0"))
    assert type(m) is MeshTri and m.p.shape == (2, 3)


def test_unused_nodes_removed_and_untagged_facets_warn():
    msh = (b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n1 0 0 0\n2 1 0 0\n7 9 9 0\n3 0 1 0\n4 1 1 0\n$EndNodes\n"
           b"$Elements\n5\n1 15 2 0 1 7\n2 2 2 1 1 1 2 3\n3 2 2 1 1 2 4 3\n4 1 2 3 1 1 2\n5 1 2 3 1 1 4\n$EndElements\n")
    with pytest.warns(UserWarning, match="not facets"):
        m = Mesh.load(msh)
    assert m.nvertices == 4 and np.allclose(m.p[:, 2], [0, 1])
    assert list(m.boundaries) == ["3"] and len(m.boundaries["3"]) == 1


# --- comparison with scikit-fem + meshio ------------------------------------

def _compare_skfem(f, boundary_only=False):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = skfem.Mesh.load(f)
        m = Mesh.load(f)
    used = np.unique(sm.t[: m.t.shape[0]])
    remap = -np.ones(sm.p.shape[1], dtype=np.int64)
    remap[used] = np.arange(len(used))
    assert np.allclose(sm.p[:, used], m.p)
    st = remap[sm.t[: m.t.shape[0]]]
    if type(m) is MeshTri:  # scikit-fem sorts triangle vertices
        assert np.array_equal(np.sort(st, axis=0), np.sort(m.t, axis=0))
    else:
        assert np.array_equal(st, m.t)

    def fset(facets, ix, rm=None):
        cols = np.asarray(facets)[:, np.asarray(ix, dtype=np.int64)]
        if rm is not None:
            cols = rm[cols]
        return {tuple(sorted(c)) for c in cols.T}

    bf = set(m.boundary_facets().tolist())
    for k, v in (sm.boundaries or {}).items():
        mine = m.boundaries[k if k is not None else ""]
        if boundary_only:
            mine = [i for i in mine if i in bf]
        assert fset(sm.facets, v, remap) == fset(m.facets, mine), k
    for k, v in (sm.subdomains or {}).items():
        if k is None or str(k).startswith("gmsh:"):
            continue
        assert np.array_equal(np.sort(v), m.subdomains[k]), k


@pytest.mark.parametrize("f", [f for f in SKFEM_MESHES if "mixed" not in f], ids=os.path.basename)
def test_vs_skfem_example_meshes(f):
    # scikit-fem keeps only boundary facets of MSH 2.2 physical groups
    v2 = open(f, "rb").read(40).split()[1].startswith(b"2")
    _compare_skfem(f, boundary_only=v2)


@pytest.mark.parametrize("f", [f for f in FIXTURES if "tri_" not in f and "quad_" not in f], ids=os.path.basename)
def test_vs_skfem_fixtures(f):
    _compare_skfem(f, boundary_only="_v22_" in f)


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
@pytest.mark.parametrize("version", ["4.1", "2.2"])
def test_skfem_reads_skfemx_msh(kind, version, tmp_path):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    m = _tagged(CLASSES[kind], 0)
    if version == "2.2":
        # MSH 2.2 repeats elements in several groups, which meshio reads as
        # separate cells: use disjoint subdomains
        m = type(m)(m.p, m.t).with_boundaries(m.boundaries).with_subdomains({"lower": m.subdomains["lower"]})
    f = tmp_path / ("m.msh" if version == "4.1" else "m.msh2")
    m.save(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import meshio
        sm = skfem.io.meshio.from_meshio(meshio.read(f, file_format="gmsh"))
    assert np.allclose(sm.p, m.p)
    if kind == "tri":
        assert np.array_equal(np.sort(sm.t, axis=0), np.sort(m.t, axis=0))
    else:
        assert np.array_equal(sm.t, m.t)
    for k, v in m.subdomains.items():
        assert np.array_equal(np.sort(sm.subdomains[k]), v)
    for k, v in m.boundaries.items():
        bf = set(m.boundary_facets().tolist())
        ix = v if version == "4.1" else [i for i in v if i in bf]
        if not len(ix):  # scikit-fem drops interior facets of MSH 2.2 files
            continue
        a = {tuple(sorted(c)) for c in sm.facets[:, sm.boundaries[k]].T}
        assert a == {tuple(sorted(c)) for c in m.facets[:, ix].T}, k


def test_skfemx_reads_skfem_msh(tmp_path):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    sm = skfem.MeshTet.init_tensor(*(np.linspace(0, 1, 3),) * 3).with_defaults()
    sm = sm.with_subdomains({"half": lambda x: x[0] < 0.5})
    f = str(tmp_path / "s.msh")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm.save(f)
    m = Mesh.load(f)
    assert np.allclose(m.p, sm.p) and np.array_equal(m.t, sm.t)
    assert np.array_equal(m.subdomains["half"], np.sort(sm.subdomains["half"]))
    for k, v in sm.boundaries.items():
        assert {tuple(sorted(c)) for c in sm.facets[:, v].T} == \
            {tuple(sorted(c)) for c in m.facets[:, m.boundaries[k]].T}
