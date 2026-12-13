"""One-dimensional meshes (MeshLine1) and line elements."""

import numpy as np
import pytest

import skfemx as F
from skfemx.helpers import dot, grad


def poisson_error(E, n, intorder=None):
    """-u'' = pi^2 sin(pi x), u(0) = u(1) = 0: L2 error of the FE solution."""
    m = F.MeshLine1(np.linspace(0.0, 1.0, n + 1) ** 1.2)
    b = F.Basis(m, E(), intorder=intorder)
    A = F.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    f = F.LinearForm(lambda v, w: np.pi ** 2 * np.sin(np.pi * w.x[0]) * v).assemble(b)
    u = F.solve(*F.condense(A, f, D=b.get_dofs()))
    e2 = F.Functional(lambda w: (w.u - np.sin(np.pi * w.x[0])) ** 2).assemble(b, u=b.interpolate(u), )
    return np.sqrt(float(e2))


@pytest.mark.parametrize("E, rate", [(F.ElementLineP1, 2), (F.ElementLineP2, 3)])
def test_poisson_convergence(E, rate):
    errs = [poisson_error(E, n, intorder=6) for n in (8, 16, 32)]
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert np.all(np.abs(rates - rate) < 0.1), rates


def test_mesh_basics():
    m = F.MeshLine1()
    assert m.p.shape == (1, 2) and m.t.shape == (2, 1) and m.dim() == 1 and m.gdim() == 1
    m = F.MeshLine(np.linspace(0, 1, 5))  # 1D array, connectivity in order
    assert np.array_equal(m.t, [[0, 1, 2, 3], [1, 2, 3, 4]])
    assert np.array_equal(np.sort(m.facets[0, m.boundary_facets()]), [0, 4])
    assert m.nfacets == 5 and m.nedges == 0
    assert m.is_materialized
    lazy = F.MeshLine1().refined(3)
    assert not lazy.is_materialized
    assert lazy.nelements == 8 and np.allclose(np.sort(lazy.p[0]), np.linspace(0, 1, 9))
    q = F.MeshLine1(np.linspace(0, 1, 3)) * F.MeshLine1(np.linspace(0, 2, 4))
    assert type(q) is F.MeshQuad1 and q.nelements == 6
    assert m.param() == pytest.approx(0.25)


def test_init_tensor_and_defaults():
    m = F.MeshLine1.init_tensor(np.array([0.0, 0.3, 1.0])).with_defaults()
    b = m.boundaries
    assert set(b) == {"left", "right"}
    assert m.facets[0, b["left"][0]] == 0 and m.facets[0, b["right"][0]] == 2


def test_refined_keeps_tags():
    m = (F.MeshLine1(np.linspace(0, 1, 5))
         .with_boundaries({"left": lambda x: x[0] < 1e-9, "end": np.array([4])})
         .with_subdomains({"half": np.array([0, 1])}))
    r = m.refined(2)
    assert r.nelements == 16
    assert np.allclose(r.p[0, r.facets[0, r.boundaries["left"]]], [0.0])
    # facet 4 is the vertex 1.0 of the original mesh
    assert np.allclose(r.p[0, r.facets[0, r.boundaries["end"]]], m.p[0, m.facets[0, 4]])
    x = r.element_midpoints()[0, r.subdomains["half"]]
    assert len(x) == 8 and np.all(x < 0.5)


def test_facet_basis_neumann_robin():
    """-u'' = 0 on (0, 1), u(0) = 0, u'(1) + 2 u(1) = 3: u = x."""
    m = F.MeshLine1(np.linspace(0, 1, 7)).with_defaults()
    E = F.ElementLineP1()
    b = F.Basis(m, E)
    fb = F.FacetBasis(m, E, facets="right")
    assert np.allclose(fb.normals.ravel(), [1.0])
    assert np.allclose(F.FacetBasis(m, E, facets="left").normals.ravel(), [-1.0])
    A = F.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    R = F.BilinearForm(lambda u, v, w: 2.0 * u * v).assemble(fb)
    g = F.LinearForm(lambda v, w: 3.0 * v).assemble(fb)
    u = F.solve(*F.condense(A + R, g, D=b.get_dofs("left")))
    assert np.allclose(u, m.p[0], atol=1e-12)
    # w.n: the outward normal of the point, here +1, so (u' n) v = u' v
    nf = F.LinearForm(lambda v, w: w.n[0] * v).assemble(F.FacetBasis(m, E))
    assert np.allclose(np.asarray(nf)[[0, 6]], [-1.0, 1.0])
    # point measure is 1
    assert float(F.Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(F.FacetBasis(m, E))) == 2.0


def test_p0_and_vector():
    m = F.MeshLine1(np.linspace(0, 2, 5))
    b0 = F.Basis(m, F.ElementLineP0())
    assert b0.N == 4
    M = F.BilinearForm(lambda u, v, w: u * v).assemble(b0).toarray()
    assert np.allclose(M, 0.5 * np.eye(4))
    bv = F.Basis(m, F.ElementVector(F.ElementLineP1()))
    assert bv.N == 5
    bv3 = F.Basis(m, F.ElementVector(F.ElementLineP1(), 3))
    assert bv3.N == 15 and F.ElementVector(F.ElementLineP1(), 3).dim == 3


def test_gmsh_roundtrip(tmp_path):
    m = (F.MeshLine1(np.linspace(0, 1, 6) ** 2).with_defaults()
         .with_subdomains({"a": lambda x: x[0] < 0.3}))
    for ext in (".msh", ".msh2", ".vtu", ".vtk"):
        fn = tmp_path / ("m" + ext)
        m.save(fn, point_data={"u": m.p[0]})
        r = F.Mesh.load(fn, read_data=True)
        assert type(r) is F.MeshLine1 and r.gdim() == 1
        assert np.allclose(r.p, m.p) and np.array_equal(r.t, m.t)
        assert {k: list(v) for k, v in r.boundaries.items()} == {k: list(v) for k, v in m.boundaries.items()}
        assert list(r.subdomains["a"]) == list(m.subdomains["a"])
        assert np.allclose(r.data["point_data"]["u"].ravel(), m.p[0])


def test_gmsh_line_mesh_from_file():
    msh = (b"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n0 1 \"a\"\n1 2 \"rod\"\n$EndPhysicalNames\n"
           b"$Nodes\n3\n1 0 0 0\n2 0.5 0 0\n3 2 0 0\n$EndNodes\n"
           b"$Elements\n3\n1 15 2 1 1 1\n2 1 2 2 1 1 2\n3 1 2 2 1 2 3\n$EndElements\n")
    m = F.Mesh.load(msh)
    assert type(m) is F.MeshLine1 and m.p.shape == (1, 3)
    assert list(m.subdomains["rod"]) == [0, 1]
    assert m.p[0, m.facets[0, m.boundaries["a"][0]]] == 0.0
    # a curve in the plane
    m2 = F.Mesh.load(msh.replace(b"2 0.5 0 0", b"2 0.5 1 0"))
    assert type(m2) is F.MeshLine1 and m2.gdim() == 2


@pytest.mark.parametrize("E", ["ElementLineP1", "ElementLineP2"])
def test_matrices_match_skfem(E):
    skfem = pytest.importorskip("skfem")
    x = np.array([0.0, 0.1, 0.35, 0.4, 0.8, 1.0])
    ms = skfem.MeshLine1(x[None, :], np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]))
    mr = F.MeshLine1(x[None, :], np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]))
    out = []
    for lib, m in ((skfem, ms), (F, mr)):
        H = __import__(lib.__name__ + ".helpers", fromlist=["x"])
        b = lib.Basis(m, getattr(lib, E)())
        a = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + (1.0 + w.x[0]) * u * v)
        f = lib.LinearForm(lambda v, w: w.x[0] ** 2 * v)
        fb = lib.FacetBasis(m, getattr(lib, E)())
        g = lib.LinearForm(lambda v, w: (2.0 + w.n[0]) * v)
        A = a.assemble(b)
        A = A.toarray() if hasattr(A, "toarray") else A
        out.append((np.asarray(A), np.asarray(f.assemble(b)), np.asarray(g.assemble(fb)), np.asarray(b.doflocs)))
    (As, fs, gs, ds), (Ar, fr, gr, dr) = out
    # same DOF locations (vertices first, then the interior nodes per element)
    assert np.allclose(ds, dr)
    assert np.allclose(As, Ar, atol=1e-13) and np.allclose(fs, fr, atol=1e-14) and np.allclose(gs, gr)


def test_viewer_payload():
    from skfemx.visuals.data import sample
    m = F.MeshLine1(np.linspace(0, 1, 4))
    b = F.Basis(m, F.ElementLineP2())
    d = sample(b, b.doflocs[0] ** 2).to_dict()
    assert d["dim"] == 1 and d["gdim"] == 1 and d["cell_type"] == "line" and d["nel"] == 3
