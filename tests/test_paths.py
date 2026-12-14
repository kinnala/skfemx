"""Paths (named sets of edges of 3D meshes): tags, predicates, orientation,
refinement, DOFs and mesh files; scikit-fem as the oracle where installed."""

import warnings

import numpy as np
import pytest

import skfemx
from skfemx import (Basis, ElementHex1, ElementHex2, ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2,
                    ElementVector, Mesh, MeshHex, MeshHex2, MeshLine, MeshQuad, MeshTet, MeshTet2, MeshTri)


def axis(x):
    return np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)


def diagonal(x):
    # edges on the plane y = x of a tensor mesh
    return np.isclose(x[0], x[1]) & np.isclose(x[2], 0.5)


def mid_line(x):
    return np.isclose(x[1], 0.5) & np.isclose(x[2], 0.5)


def _tensor(cls, n=3):
    x = np.linspace(0, 1, n)
    if cls._quadratic:
        return cls.from_mesh(cls._linear_type().init_tensor(x, x, x))
    return cls.init_tensor(x, x, x)


def _pairs(m, ix):
    """Vertex coordinates of the edges of a path, in traversal order for
    oriented paths, as a set of rounded tuples (independent of numbering)."""
    e = np.asarray(m.edges)[:, np.asarray(ix)]
    ori = getattr(ix, "ori", None)
    if ori is not None:
        e = np.where(np.asarray(ori) == 1, e[::-1], e)
        key = lambda a, b: (a, b)  # noqa: E731
    else:
        key = lambda a, b: tuple(sorted((a, b)))  # noqa: E731
    p = np.round(np.asarray(m.p)[:, :], 10)
    return {key(tuple(p[:, a]), tuple(p[:, b])) for a, b in e.T}


# -- tags ---------------------------------------------------------------------
def test_with_paths_predicates_and_index_sets():
    m = _tensor(MeshTet).with_paths({"axis": axis})
    ix = m.paths["axis"]
    assert len(ix) == 2
    assert np.all(axis(m.p[:, m.edges[:, ix]].mean(axis=1)))
    assert np.array_equal(ix, m.edges_satisfying(axis))
    # index sets: sorted and unique
    m2 = _tensor(MeshTet).with_paths({"a": ix[::-1].copy(), "b": np.concatenate([ix, ix])})
    assert np.array_equal(m2.paths["a"], np.sort(ix))
    assert np.array_equal(m2.paths["b"], np.sort(ix))
    # with_paths keeps the other tags and is lazy
    m3 = MeshTet().refined(2).with_defaults().with_subdomains({"s": lambda x: x[0] < 0.5})
    m3 = m3.with_paths({"axis": axis})
    assert not m3.is_materialized
    assert set(m3.boundaries) == {"left", "right", "bottom", "top", "front", "back"}
    assert len(m3.subdomains["s"]) > 0 and len(m3.paths["axis"]) == 4


def test_boundaries_only_and_boundary_edges():
    m = _tensor(MeshHex, 4)
    be = m.boundary_edges()
    # the edges of the boundary facets
    fe = set()
    for f in m.boundary_facets():
        v = set(m.facets[:, f])
        fe |= {e for e in range(m.nedges) if set(m.edges[:, e]) <= v}
    assert set(be) == fe
    both = m.with_paths({"a": lambda x: np.isclose(x[2], 1 / 3)})
    bnd = m.with_paths({"a": lambda x: np.isclose(x[2], 1 / 3)}, boundaries_only=True)
    assert len(bnd.paths["a"]) < len(both.paths["a"])
    assert np.all(np.isin(bnd.paths["a"], be))


def test_oriented_paths():
    m = _tensor(MeshTet)
    o = m.edges_satisfying(axis, tangent=[0.0, 0.0, -1.0])
    assert np.array_equal(o, m.edges_satisfying(axis))
    d = m.p[2, m.edges[1, o]] - m.p[2, m.edges[0, o]]
    assert np.array_equal(o.ori, (d > 0).astype(int))
    mo = m.with_paths({"down": o})
    assert np.array_equal(mo.paths["down"].ori, o.ori)
    assert np.array_equal(mo.path_orientations["down"], o.ori)
    assert "down" not in m.with_paths({"down": np.asarray(o)}).path_orientations
    # tangent as a function of the midpoints
    o2 = m.edges_satisfying(axis, tangent=lambda x: -np.ones_like(x))
    assert np.array_equal(o2.ori, o.ori)


@pytest.mark.parametrize("cls", [MeshTri, MeshQuad, MeshLine])
def test_paths_need_3d(cls):
    m = cls()
    msg = "Paths are supported only for meshes with three-dimensional elements"
    with pytest.raises(ValueError, match=msg):
        m.with_paths({"a": lambda x: x[0] == 0})
    with pytest.raises(ValueError, match=msg):
        m.edges_satisfying(lambda x: x[0] == 0)


def test_bad_paths():
    with pytest.raises(ValueError, match="edge index out of range"):
        MeshTet().with_paths({"a": np.array([10 ** 6])}).paths
    with pytest.raises(TypeError):
        MeshTet().with_paths({"a": np.array([0.5])})


# -- refinement -----------------------------------------------------------------
@pytest.mark.parametrize("cls", [MeshTet, MeshHex, MeshTet2, MeshHex2])
@pytest.mark.parametrize("oriented", [False, True])
def test_index_paths_survive_refinement(cls, oriented):
    m = _tensor(cls)
    for name, f in (("axis", axis), ("diag", diagonal), ("mid", mid_line)):
        ix = m.edges_satisfying(f, tangent=[1.0, 1.0, 1.0] if oriented else None)
        if len(ix) == 0:
            continue
        mi = m.with_paths({name: ix})
        for k in (1, 2):
            r = mi.refined(k)
            assert not r.is_materialized
            got = r.paths[name]
            assert len(got) == len(ix) * 2 ** k
            # the same as evaluating the predicate on the refined mesh
            assert np.array_equal(got, r.edges_satisfying(f))
            if oriented:
                ref = r.edges_satisfying(f, tangent=[1.0, 1.0, 1.0])
                assert np.array_equal(got.ori, ref.ori), (name, k)
            else:
                assert getattr(got, "ori", None) is None


def test_refined_skip_flags():
    m = MeshTet().refined(1).with_defaults().with_subdomains({"s": np.array([0, 1])})
    m = m.with_paths({"a": m.edges_satisfying(axis), "b": axis})
    r = m.refined(1)
    assert r.paths.keys() == {"a", "b"} and r.boundaries and r.subdomains
    r = m.refined(2, skip_paths=True)
    assert not r.paths and r.boundaries and r.subdomains
    r = m.refined(1, skip_boundaries=True, skip_subdomains=True)
    assert r.paths.keys() == {"a", "b"} and not r.boundaries and not r.subdomains
    # chained lazy refinements keep the flags
    r = m.refined(1, skip_paths=True).refined(1)
    assert not r.paths and r.nelements == m.nelements * 64


# -- transforms keep the paths ---------------------------------------------------
def test_transforms_keep_paths():
    m = _tensor(MeshTet).with_paths({"axis": axis})
    s = m.scaled(2.0)
    assert np.array_equal(s.paths["axis"], m.paths["axis"])
    assert np.allclose(s.p, 2 * m.p)
    assert np.array_equal(s.translated([1.0, 0.0, 0.0]).refined(1).paths["axis"], m.refined(1).paths["axis"])


# -- dofs -----------------------------------------------------------------------
@pytest.mark.parametrize("cls,elem", [(MeshTet, ElementTetP1), (MeshTet, ElementTetP2), (MeshHex, ElementHex1),
                                      (MeshHex, ElementHex2), (MeshTet2, ElementTetP2)])
def test_edge_dofs(cls, elem):
    m = _tensor(cls).refined(1).with_paths({"axis": axis, "mid": mid_line})
    for e in (elem(), ElementVector(elem())):
        b = Basis(m, e)
        D = np.asarray(b.get_dofs(edges="axis"))
        x = b.doflocs[:, D]
        assert np.all(axis(x))
        # all dofs on the axis: those of its vertices and edges
        assert np.array_equal(D, np.nonzero(axis(b.doflocs))[0])
        both = np.asarray(b.get_dofs(edges=["axis", "mid"]))
        assert np.array_equal(both, np.union1d(D, np.asarray(b.get_dofs(edges="mid"))))
        # edges=None is "not given" (the boundary facets), as in scikit-fem;
        # Mesh.normalize_edges(None) is all paths
        assert np.array_equal(np.asarray(b.get_dofs(edges=m.normalize_edges(None))), both)
        assert np.array_equal(np.asarray(b.get_dofs(edges=axis)), D)
        assert np.array_equal(np.asarray(b.get_dofs(edges=m.paths["axis"])), D)
        if isinstance(e, ElementVector):
            assert np.array_equal(np.asarray(b.get_dofs(edges="axis").all("u^1")), D[::3])
            assert len(np.asarray(b.get_dofs(edges="axis", skip=["u^1", "u^2"]))) == len(D) // 3


def test_edge_dofs_need_3d():
    b = Basis(MeshTri(), ElementTriP1())
    with pytest.raises(ValueError, match="three-dimensional"):
        np.asarray(b.get_dofs(edges=np.array([0])))


def test_node_and_element_dofs():
    m = MeshTri().refined(2)
    b = Basis(m, ElementTriP2())
    D = np.asarray(b.get_dofs(nodes=[0, 3]))
    assert np.array_equal(D, [0, 3])
    assert np.array_equal(np.asarray(b.get_dofs(nodes=(1.0, 1.0))), [3])
    assert np.array_equal(np.asarray(b.get_dofs(nodes=lambda x: x[0] == 0)), m.nodes_satisfying(lambda x: x[0] == 0))
    E = np.asarray(b.get_dofs(elements=[0]))
    assert np.array_equal(E, np.sort(b.element_dofs[:, 0]))
    sub = m.with_subdomains({"left": lambda x: x[0] < 0.5})
    bs = Basis(sub, ElementTriP2())
    E = np.asarray(bs.get_dofs(elements="left"))
    assert np.array_equal(E, np.unique(bs.element_dofs[:, sub.subdomains["left"]]))
    # interior dofs of 3D elements
    bt = Basis(MeshHex().refined(1), ElementHex2())
    E = np.asarray(bt.get_dofs(elements=np.array([2, 5])))
    assert np.array_equal(E, np.unique(bt.element_dofs[:, [2, 5]]))


def test_project_on_elements():
    # Basis.project(elements=...) goes through get_dofs(elements=...)
    m = MeshTri().refined(3)
    b = Basis(m, ElementTriP1())
    x = b.project(lambda x: x[0] ** 2, elements=lambda x: x[0] < 0.5)
    I = np.asarray(b.get_dofs(elements=lambda x: x[0] < 0.5))
    assert np.all(x[np.setdiff1d(np.arange(b.N), I)] == 0)
    sk = pytest.importorskip("skfem")
    sb = sk.Basis(sk.MeshTri(m.p, m.t, sort_t=False), sk.ElementTriP1())
    assert np.allclose(x, sb.project(lambda x: x[0] ** 2, elements=lambda x: x[0] < 0.5), atol=1e-12)


# -- mesh files -------------------------------------------------------------------
@pytest.mark.parametrize("cls", [MeshTet, MeshHex, MeshTet2])
@pytest.mark.parametrize("suffix,kw", [("vtk", {}), ("vtu", {}), ("vtu", {"compress": True}), ("msh", {}),
                                       ("msh", {"binary": True}), ("msh2", {})])
@pytest.mark.parametrize("nref", [0, 1])
def test_file_roundtrip(cls, suffix, kw, nref, tmp_path):
    m = _tensor(cls).with_paths({"axis": axis, "mid": mid_line}).with_defaults().refined(nref)
    f = str(tmp_path / f"m.{suffix}")
    m.save(f, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = Mesh.load(f)
    assert type(r) is type(m)
    assert np.allclose(r.p, m.p) and np.array_equal(r.t, m.t)
    assert r.paths.keys() == {"axis", "mid"}
    for k, v in m.paths.items():
        assert np.array_equal(r.paths[k], v), k
    assert r.boundaries.keys() == m.boundaries.keys()


def test_oriented_path_written_as_lines(tmp_path):
    m = _tensor(MeshTet).refined(1)
    m = m.with_paths({"down": m.edges_satisfying(axis, tangent=[0, 0, -1])})
    f = str(tmp_path / "m.msh")
    m.save(f)
    d = skfemx.io.gmsh.read(f)
    # read back unoriented
    assert np.array_equal(d["paths"]["down"], m.paths["down"])
    assert d["path_orientations"] == {}


def test_gmsh_line_groups_not_edges_warn():
    # a physical curve whose line elements are not edges of the mesh
    m = MeshTet()
    assert m.edges.shape[1] == len({tuple(c) for c in m.edges.T})
    assert not any(set(c) == {0, 7} for c in m.edges.T)  # the diagonal is not an edge
    tets = "".join(f"{e + 1} 4 2 1 1 " + " ".join(str(v + 1) for v in m.t[:, e]) + "\n" for e in range(5))
    lines = "$Elements\n6\n" + tets + "6 1 2 2 2 1 8\n$EndElements\n"
    nodes = "$Nodes\n8\n" + "".join(f"{i + 1} {x} {y} {z}\n" for i, (x, y, z) in enumerate(m.p.T)) + "$EndNodes\n"
    head = '$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n1\n1 2 "diag"\n$EndPhysicalNames\n'
    with pytest.warns(UserWarning, match="not edges of the mesh"):
        r = Mesh.load((head + nodes + lines).encode(), file_format="gmsh")
    assert "diag" not in r.paths


# -- scikit-fem as the oracle ---------------------------------------------------------
skfem_cases = [("MeshTet", ElementTetP2, "ElementTetP2"), ("MeshHex", ElementHex2, "ElementHex2"),
               ("MeshTet2", ElementTetP2, "ElementTetP2"), ("MeshTet", ElementTetP1, "ElementTetP1")]


def _skfem_mesh(sk, name):
    x = np.linspace(0, 1, 3)
    if name == "MeshTet2":
        return sk.MeshTet2.init_ball(1)
    return getattr(sk, name).init_tensor(x, x, x)


def _skfemx_mesh(sm, name):
    if name == "MeshTet2":
        return MeshTet2(np.asarray(sm.doflocs), np.asarray(sm.dofs.element_dofs))
    return getattr(skfemx, name)(sm.p, sm.t)


def _ball_axis(x):
    return np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)


@pytest.mark.parametrize("name,elem,skelem", skfem_cases)
@pytest.mark.parametrize("oriented", [False, True])
def test_vs_skfem(name, elem, skelem, oriented, tmp_path):
    sk = pytest.importorskip("skfem")
    pytest.importorskip("scipy.spatial")
    sm = _skfem_mesh(sk, name)
    m = _skfemx_mesh(sm, name)
    preds = {"axis": _ball_axis, "mid": lambda x: np.isclose(x[2], 0.0) & np.isclose(x[1], 0.0)}
    t = [0.3, 0.2, 1.0] if oriented else None
    sm = sm.with_paths({k: sm.edges_satisfying(f, tangent=t) for k, f in preds.items()})
    m = m.with_paths({k: m.edges_satisfying(f, tangent=t) for k, f in preds.items()})
    for k in preds:
        assert len(m.paths[k]) > 0
        assert _pairs(m, m.paths[k]) == _pairs(sm, sm.paths[k]), k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sr = sm.refined(2)
    r = m.refined(2)
    # (scikit-fem's p is all nodes of quadratic meshes)
    assert np.allclose(np.sort(r.doflocs, axis=1), np.sort(sr.doflocs, axis=1))
    for k in preds:
        assert _pairs(r, r.paths[k]) == _pairs(sr, sr.paths[k]), k
    # DOFs along the paths: same locations and names
    sb, b = sk.Basis(sr, getattr(sk, skelem)()), Basis(r, elem())
    for k in preds:
        sD = sb.get_dofs(edges=k).flatten()
        D = np.asarray(b.get_dofs(edges=k))
        assert len(sD) == len(D)
        xs = {tuple(c) for c in np.round(sb.doflocs[:, sD], 10).T}
        assert xs == {tuple(c) for c in np.round(b.doflocs[:, D], 10).T}, k
    # files: scikit-fem reads skfemx's VTK files and vice versa
    pytest.importorskip("meshio")
    f = str(tmp_path / "x.vtu")
    r.save(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = sk.Mesh.load(f)
        for k in preds:
            assert _pairs(back, back.paths[k]) == _pairs(r, np.asarray(r.paths[k])), k
        f2 = str(tmp_path / "y.vtk")
        sr.save(f2)
    r2 = Mesh.load(f2)
    for k in preds:
        assert _pairs(r2, r2.paths[k]) == _pairs(sr, np.asarray(sr.paths[k])), k


def test_get_dofs_nodes_elements_vs_skfem():
    sk = pytest.importorskip("skfem")
    sm = sk.MeshTet().refined(1)
    m = MeshTet(sm.p, sm.t)
    sb, b = sk.Basis(sm, sk.ElementTetP2()), Basis(m, ElementTetP2())

    def locs(basis, D):
        return {tuple(c) for c in np.round(basis.doflocs[:, np.asarray(D)], 10).T}
    for nodes in ([0, 3], (1.0, 1.0, 1.0), lambda x: x[0] == 0):
        assert locs(sb, sb.get_dofs(nodes=nodes).flatten()) == locs(b, b.get_dofs(nodes=nodes))
    for el in ([0, 5], lambda x: x[0] < 0.5):
        assert locs(sb, sb.get_dofs(elements=el).flatten()) == locs(b, b.get_dofs(elements=el))


def test_from_to_skfem_paths():
    sk = pytest.importorskip("skfem")
    sm = sk.MeshTet().refined(1)
    sm = sm.with_paths({"a": sm.edges_satisfying(axis, tangent=[0, 0, -1]), "b": sm.edges_satisfying(mid_line)})
    m = Mesh.from_skfem(sm)
    for k in ("a", "b"):
        assert _pairs(m, m.paths[k]) == _pairs(sm, sm.paths[k])
    back = m.to_skfem()
    for k in ("a", "b"):
        assert _pairs(back, back.paths[k]) == _pairs(sm, sm.paths[k])
    assert hasattr(back.paths["a"], "ori") and not hasattr(back.paths["b"], "ori")


@pytest.mark.parametrize("cls", [MeshTet, MeshTet2])
def test_load_ignore_orientation_keeps_paths(cls, tmp_path):
    m = _tensor(cls).with_paths({"axis": axis}).with_defaults()
    m = m.with_boundaries({"o": m.facets_satisfying(lambda x: np.isclose(x[0], 0.5))})
    f = str(tmp_path / "m.vtu")
    m.save(f)
    r = Mesh.load(f, ignore_orientation=True, ignore_interior_facets=True)
    assert type(r) is type(m)
    assert np.allclose(r.doflocs, m.doflocs)
    assert np.array_equal(r.paths["axis"], m.paths["axis"])
    assert len(r.boundaries["o"]) == 0 and len(r.boundaries["left"]) > 0
