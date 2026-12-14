"""Quadratic (curved) meshes: MeshTri2, MeshQuad2, MeshTet2, MeshHex2."""

import os
import warnings

import numpy as np
import pytest

import skfemx as F
from skfemx.helpers import dot, grad

DATA = os.path.join(os.path.dirname(__file__), "data")
ONE = F.Functional(lambda w: 1.0 + 0.0 * w.x[0])
QUADRATIC = [(F.MeshTri2, F.ElementTriP2), (F.MeshQuad2, F.ElementQuad2), (F.MeshTet2, F.ElementTetP2),
             (F.MeshHex2, F.ElementHex2)]


def rates(e):
    e = np.asarray(e)
    return np.log2(e[:-1] / e[1:])


def test_disk_area_converges_with_quadratic_geometry():
    e1, e2 = [], []
    for n in range(1, 5):
        e1.append(abs(float(ONE.assemble(F.Basis(F.MeshTri1.init_circle(n), F.ElementTriP1()))) - np.pi))
        e2.append(abs(float(ONE.assemble(F.Basis(F.MeshTri2.init_circle(n), F.ElementTriP2(), intorder=6))) - np.pi))
    assert np.all(np.abs(rates(e1) - 2) < 0.1)
    assert np.all(rates(e2) > 3.8)
    assert e2[-1] < 1e-3 * e1[-1]


def test_ball_volume_converges_with_quadratic_geometry():
    vol = 4 / 3 * np.pi
    e1 = [abs(float(ONE.assemble(F.Basis(F.MeshTet1.init_ball(n), F.ElementTetP1()))) - vol) for n in (1, 2, 3)]
    e2 = [abs(float(ONE.assemble(F.Basis(F.MeshTet2.init_ball(n), F.ElementTetP2(), intorder=6))) - vol)
          for n in (1, 2, 3)]
    assert np.all(rates(e1) > 1.7) and np.all(rates(e1) < 2.2)
    assert np.all(rates(e2) > 3.7)


def test_isoparametric_p2_poisson_on_disk():
    """u = cos(pi r^2 / 2): P2 on the quadratic disk converges at rate ~3 in
    L2, P2 on the polygonal (linear) mesh at rate 2."""
    ex = lambda x: np.cos(np.pi * (x[0] ** 2 + x[1] ** 2) / 2)  # noqa: E731

    def f(x):
        r2 = x[0] ** 2 + x[1] ** 2
        return 2 * np.pi * np.sin(np.pi * r2 / 2) + np.pi ** 2 * r2 * np.cos(np.pi * r2 / 2)

    errs = {1: [], 2: []}
    for n in (2, 3, 4):
        for k, m in ((1, F.MeshTri1.init_circle(n)), (2, F.MeshTri2.init_circle(n))):
            b = F.Basis(m, F.ElementTriP2(), intorder=8)
            A = F.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
            rhs = F.LinearForm(lambda v, w: f(w.x) * v).assemble(b)
            u = F.solve(*F.condense(A, rhs, D=b.get_dofs()))
            e = F.Functional(lambda w: (w.u - ex(w.x)) ** 2).assemble(b, u=b.interpolate(u))
            errs[k].append(np.sqrt(float(e)))
    assert np.all(np.abs(rates(errs[1]) - 2) < 0.15)
    assert np.all(rates(errs[2]) > 2.5)
    assert errs[2][-1] < errs[1][-1] / 50


@pytest.mark.parametrize("M, E", QUADRATIC)
def test_defaults_and_constructors(M, E):
    m = M()
    lin = M._linear_type()()
    assert isinstance(m, M._linear_type())
    assert np.allclose(m.p, lin.p) and np.array_equal(m.t, lin.t)
    assert m.doflocs.shape[1] == F.Basis(lin, E()).N
    assert not m.affine and lin.affine == (m._kind in ("tri", "tet"))
    # (doflocs, t) with vertex connectivity: skfemx's node numbering
    r = M(m.doflocs, m.t)
    assert np.allclose(r.doflocs, m.doflocs)
    # (nodes, t) listing all nodes of each element: any node numbering
    b = F.Basis(m, E())
    perm = np.random.default_rng(0).permutation(m.doflocs.shape[1])
    inv = np.argsort(perm)
    full = M(m.doflocs[:, perm], inv[b.element_dofs])
    assert np.allclose(full.doflocs[:, F.Basis(full, E()).element_dofs], m.doflocs[:, b.element_dofs])
    # straight sides: same matrices as the linear mesh
    a = F.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v)
    x = np.linspace(0, 1, 3)
    lin2 = lin.init_tensor(*([x] * lin.dim()))
    q2 = M.from_mesh(lin2)
    assert not q2.is_materialized
    A1 = a.assemble(F.Basis(lin2, E())).toarray()
    A2 = a.assemble(F.Basis(q2, E())).toarray()
    assert np.allclose(A1, A2, atol=1e-12)


@pytest.mark.parametrize("M, E", QUADRATIC)
def test_refined_via_linear_mesh_keeps_tags(M, E):
    m = M.from_mesh(M._linear_type()().refined(1)).with_defaults().with_subdomains({"s": lambda x: x[0] < 0.5})
    r = m.refined(1)
    assert type(r) is M and r.nelements == m.nelements * 2 ** m.dim()
    assert set(r.boundaries) == set(m.boundaries)
    lr = m.to_linear().refined(1)
    assert np.allclose(r.p, lr.p) and np.array_equal(r.t, lr.t)
    for k in r.boundaries:
        assert np.array_equal(r.boundaries[k], lr.boundaries[k])
    assert np.array_equal(r.subdomains["s"], lr.subdomains["s"])


def test_curved_refinement():
    m = F.MeshTri2.init_circle(1)
    r_straight = m.refined(2)
    r_curved = m.refined(2, curved=True)
    bs = F.Basis(r_curved, F.ElementTriP2())
    D = bs.get_dofs().flatten()
    # the nodes of the refined boundary follow the quadratic boundary closely
    assert np.abs(np.linalg.norm(r_curved.doflocs[:, D], axis=0) - 1).max() < 2e-3
    D0 = F.Basis(r_straight, F.ElementTriP2()).get_dofs().flatten()
    assert np.abs(np.linalg.norm(r_straight.doflocs[:, D0], axis=0) - 1).max() > 1e-2
    a_c = float(ONE.assemble(bs))
    a_s = float(ONE.assemble(F.Basis(r_straight, F.ElementTriP2())))
    a_0 = float(ONE.assemble(F.Basis(m, F.ElementTriP2())))
    # curved refinement keeps the area of the quadratic mesh (up to the
    # interpolation of the quadratic map), straight refinement loses it
    assert abs(a_c - a_0) < 1e-3 < abs(a_s - a_0)


def test_curved_facets():
    """Normals and measures of curved boundary facets."""
    m = F.MeshTri2.init_circle(3)
    fb = F.FacetBasis(m, F.ElementTriP2(), intorder=8)
    assert abs(float(ONE.assemble(fb)) - 2 * np.pi) < 1e-5
    n = fb.normals
    # normals are unit and (nearly) radial
    assert np.allclose(np.linalg.norm(n, axis=0), 1.0)
    # divergence theorem on the discrete domain: int x.n ds = 2 |area|
    flux = F.Functional(lambda w: dot(w.n, w.x)).assemble(fb)
    area = ONE.assemble(F.Basis(m, F.ElementTriP2(), intorder=8))
    assert abs(float(flux) - 2 * float(area)) < 1e-10


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
def test_gmsh_quadratic_matches_skfem_loader(kind):
    skfem = pytest.importorskip("skfem")
    pytest.importorskip("meshio")
    E = {"tri": "ElementTriP2", "quad": "ElementQuad2", "tet": "ElementTetP2", "hex": "ElementHex2"}[kind]
    for v in ("22", "41"):
        fn = os.path.join(DATA, f"{kind}_p2_v{v}_ascii.msh")
        m = F.Mesh.load(fn)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = skfem.Mesh.load(fn)
        assert type(m).__name__ == type(sm).__name__
        b, sb = F.Basis(m, getattr(F, E)()), skfem.Basis(sm, getattr(skfem, E)())
        # the same nodes in every element, in the same local order
        xr = b.doflocs[:, b.element_dofs]
        xs = sb.doflocs[:, sb.element_dofs]
        assert np.allclose(xr, xs, atol=1e-14)


@pytest.mark.parametrize("Ms, Es", [("MeshTri2", "ElementTriP2"), ("MeshQuad2", "ElementQuad2"),
                                    ("MeshTet2", "ElementTetP2"), ("MeshHex2", "ElementHex2")])
def test_node_numbering_and_matrices_match_skfem(Ms, Es):
    """Same curved geometry in both packages (converted through all nodes
    per element): per-element nodes agree and the matrices agree up to the
    DOF numbering."""
    skfem = pytest.importorskip("skfem")
    spatial = pytest.importorskip("scipy.spatial")
    sm = getattr(skfem, Ms)().refined(1)
    # curve the geometry
    d = sm.doflocs.copy()
    d[0] = d[0] + 0.05 * np.sin(np.pi * d[1]) * (1 + d[0])
    sm = getattr(skfem, Ms)(d, sm.t)
    mr = F.Mesh.from_skfem(sm)
    assert type(mr).__name__ == Ms
    sb, rb = skfem.Basis(sm, getattr(skfem, Es)()), F.Basis(mr, getattr(F, Es)())
    assert np.allclose(sb.doflocs[:, sb.element_dofs], rb.doflocs[:, rb.element_dofs])
    # and back
    assert np.allclose(mr.to_skfem().doflocs[:, sb.element_dofs], sb.doflocs[:, sb.element_dofs])
    out = []
    for lib, m in ((skfem, sm), (F, mr)):
        H = __import__(lib.__name__ + ".helpers", fromlist=["x"])
        # curved cells integrate inexactly: the default order 4, whose rules
        # are the same in both packages
        b = lib.Basis(m, getattr(lib, Es)(), intorder=4)
        A = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + w.x[0] * u * v).assemble(b)
        f = lib.LinearForm(lambda v, w: w.x[1] * v).assemble(b)
        fb = lib.FacetBasis(m, getattr(lib, Es)(), intorder=4)
        g = lib.LinearForm(lambda v, w: (1.0 + w.n[0]) * v).assemble(fb)
        A = A.toarray() if hasattr(A, "toarray") else np.asarray(A.to_scipy().toarray())
        out.append((A, np.asarray(f), np.asarray(g), b.doflocs))
    (As, fs, gs, ds), (Ar, fr, gr, dr) = out
    dist, ix = spatial.cKDTree(ds.T).query(dr.T)
    assert dist.max() < 1e-12
    assert np.allclose(Ar, As[np.ix_(ix, ix)], atol=1e-11)
    assert np.allclose(fr, fs[ix], atol=1e-13) and np.allclose(gr, gs[ix], atol=1e-12)


def test_ex31_mesh_eigenvalues():
    """scikit-fem's docs/examples/ex31.py mesh (quad9 nodes in the external
    format) with biquadratic elements: the same eigenvalues as scikit-fem
    (ex31 itself uses ElementQuadP(5), which skfemx does not have)."""
    sla = pytest.importorskip("scipy.sparse.linalg")
    p = np.array([[0., 1., 1., 0., 0.5, 0., 1., 0.5, 0.5, 0.25, -0.1, 0.75, 0.9, 1.1, 0.75, 0.1, 0.25, 0.5,
                   0.25, 0.75, 0.5, 0.25, 0.75, 0.75, 0.25],
                  [0., 0., 1., 1., 0., 0.5, 0.5, 1., 0.5, 0.1, 0.25, -0.1, 0.25, 0.75, 0.9, 0.75, 1.1, 0.25,
                   0.5, 0.5, 0.75, 0.25, 0.25, 0.75, 0.75]])
    t = np.array([[0, 4, 8, 5], [4, 1, 6, 8], [8, 6, 2, 7], [5, 8, 7, 3], [9, 11, 19, 18], [17, 12, 13, 20],
                  [18, 19, 14, 16], [10, 17, 20, 15], [21, 22, 23, 24]])

    def eig(lib, m):
        H = __import__(lib.__name__ + ".helpers", fromlist=["x"])
        b = lib.Basis(m, lib.ElementQuad2())
        A = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v))).assemble(b)
        M = lib.BilinearForm(lambda u, v, w: u * v).assemble(b)
        A, M = [X.to_scipy() if hasattr(X, "to_scipy") else X for X in (A, M)]
        keep = np.setdiff1d(np.arange(b.N), np.asarray(b.get_dofs()).ravel())
        return np.sort(sla.eigsh(A[keep][:, keep], 6, M[keep][:, keep], sigma=0.0)[0])

    m = F.MeshQuad2(p, t)
    L = eig(F, m)
    assert L[0] < L[1] <= L[2] < L[5]
    # curved refinement: the eigenvalues of the curved domain converge
    L2 = eig(F, m.refined(2, curved=True))
    assert abs(L2[0] - L[0]) / L[0] < 0.05
    skfem = pytest.importorskip("skfem")
    assert np.allclose(L, eig(skfem, skfem.MeshQuad2(p, t)), rtol=1e-10)


def test_writers_roundtrip(tmp_path):
    for m in (F.MeshTri2.init_circle(1), F.MeshTri2.from_mesh(F.MeshTri().refined(1)).with_defaults(),
              F.MeshTet2.init_ball(1), F.MeshQuad2().refined(1).with_defaults(), F.MeshHex2().with_defaults()):
        for ext in (".msh", ".msh2", ".vtu", ".vtk"):
            fn = tmp_path / ("q" + ext)
            m.save(fn)
            r = F.Mesh.load(fn)
            assert type(r) is type(m)
            assert np.allclose(r.doflocs, m.doflocs) and np.array_equal(r.t, m.t)
            assert set(r.boundaries) == set(m.boundaries)
            for k in m.boundaries:
                assert np.array_equal(r.boundaries[k], m.boundaries[k])


def test_surface_quadratic_sphere_area():
    e = [abs(float(ONE.assemble(F.Basis(F.MeshTri2.init_sphere(n), F.ElementTriP2(), intorder=6))) - 4 * np.pi)
         for n in (1, 2, 3)]
    assert np.all(rates(e) > 3.7)


def test_viewer_samples_curved_cells():
    from skfemx.visuals.data import sample
    m = F.MeshTri2.init_circle(1)
    v = sample(F.Basis(m, F.ElementTriP2()), m.doflocs[0])
    assert v.meta["nrefs"] >= 3
    # sampled points on the boundary edges lie on the quadratic boundary,
    # not on the chords
    r = np.linalg.norm(v.points, axis=1)
    # 8 boundary edges with 2^3 + 1 points each
    assert r.max() <= 1.0 + 1e-12 and np.sum(r > 0.999) >= 8 * 8


@pytest.mark.parametrize("M", [F.MeshTri2, F.MeshQuad2, F.MeshTet2, F.MeshHex2])
def test_quadratic_init_tensor(M):
    # the linear class's tensor mesh with straight sides, like from_mesh
    lin = M._linear_type()
    xs = [np.linspace(0, 1, 3), np.linspace(0, 2, 4), np.linspace(-1, 0, 2)][: lin._dim]
    m = M.init_tensor(*xs)
    ref = M.from_mesh(lin.init_tensor(*xs))
    assert type(m) is M and not m.is_materialized
    assert np.array_equal(m.doflocs, ref.doflocs) and np.array_equal(m.t, ref.t)
    vol = np.prod([x[-1] - x[0] for x in xs])
    E = {F.MeshTri2: F.ElementTriP2, F.MeshQuad2: F.ElementQuad2, F.MeshTet2: F.ElementTetP2,
         F.MeshHex2: F.ElementHex2}[M]
    assert np.isclose(F.Basis(m, E()).dx.sum(), vol)
    # p of the vertices only: an immediate error that points to from_mesh
    lm = lin.init_tensor(*xs)
    with pytest.raises(ValueError, match="from_mesh"):
        M(lm.p, lm.t)


def test_quadratic_init_sqsymmetric():
    m = F.MeshTri2.init_sqsymmetric()
    assert type(m) is F.MeshTri2
    assert np.array_equal(m.doflocs, F.MeshTri2.from_mesh(F.MeshTri.init_sqsymmetric()).doflocs)
