"""Cross-checks against scikit-fem on identical meshes (skipped if unavailable)."""

import importlib

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")
spatial = pytest.importorskip("scipy.spatial")
import skfemx  # noqa: E402

PAIRS = [
    ("MeshTri", "ElementTriP1", 3), ("MeshTri", "ElementTriP2", 3),
    ("MeshQuad", "ElementQuad1", 3), ("MeshQuad", "ElementQuad2", 3),
    ("MeshTet", "ElementTetP1", 2), ("MeshTet", "ElementTetP2", 2),
    ("MeshHex", "ElementHex1", 2), ("MeshHex", "ElementHex2", 1),
]


def poisson(lib, mesh, E, facet_term):
    H = importlib.import_module(lib.__name__ + ".helpers")
    b = lib.Basis(mesh, E())
    # polynomial data that the default quadrature integrates exactly, so the
    # results must agree to rounding even though the quadrature rules differ
    a = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + 2.0 * u * v)
    f = lib.LinearForm(lambda v, w: (1.0 + w.x[1]) * v)
    A, F = a.assemble(b), f.assemble(b)
    if facet_term:
        fb = lib.FacetBasis(mesh, E())
        A = A + lib.BilinearForm(lambda u, v, w: (1.0 + w.n[0] ** 2) * u * v).assemble(fb)
        F = F + lib.LinearForm(lambda v, w: w.x[0] * v).assemble(fb)
        return b, lib.solve(A, F)
    return b, lib.solve(*lib.condense(A, F, D=b.get_dofs(lambda x: x[0] == 0.0)))


@pytest.mark.parametrize("Ms, Es, n", PAIRS)
@pytest.mark.parametrize("facet_term", [False, True])
def test_same_solution(Ms, Es, n, facet_term):
    ms = getattr(skfem, Ms)().refined(n)
    mr = getattr(skfemx, Ms)(ms.p, ms.t)
    bs, xs = poisson(skfem, ms, getattr(skfem, Es), facet_term)
    br, xr = poisson(skfemx, mr, getattr(skfemx, Es), facet_term)
    dist, ix = spatial.cKDTree(bs.doflocs.T).query(br.doflocs.T)
    assert dist.max() < 1e-12
    assert np.allclose(xr, xs[ix], rtol=1e-9, atol=1e-12)


def test_composite_dofnames_match():
    counts = []
    for lib in (skfem, skfemx):
        e = lib.ElementVector(lib.ElementTriP2()) * lib.ElementTriP1()
        b = lib.Basis(lib.MeshTri().refined(1), e)
        counts.append([len(np.asarray(b.get_dofs().all(n))) for n in (["u^1^1", "u^2^1"], ["u^2"], ["u^1^1"])])
    assert counts[0] == counts[1]


def _scipy(M):
    import scipy.sparse as sp
    M = M.evaluate() if hasattr(M, "evaluate") else M
    if hasattr(M, "csc"):
        d, i, p = M.csc()
        return sp.csc_matrix((np.asarray(d), np.asarray(i), np.asarray(p)), shape=M.shape)
    return sp.csc_matrix(M)


@pytest.mark.parametrize("Ms, Es, n", [("MeshTri", "ElementTriP1", 7), ("MeshTet", "ElementTetP1", 4), ("MeshQuad", "ElementQuad1", 7)])
def test_partitioned_assembly(Ms, Es, n):
    """Meshes large enough for many assembly blocks and interface colours."""
    ms = getattr(skfem, Ms)().refined(n)
    mr = getattr(skfemx, Ms)(ms.p, ms.t)
    out = []
    for lib, m in ((skfem, ms), (skfemx, mr)):
        H = importlib.import_module(lib.__name__ + ".helpers")
        b = lib.Basis(m, getattr(lib, Es)())
        fb = lib.FacetBasis(m, getattr(lib, Es)())
        a = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + (1.0 + w.x[0]) * u * v)
        f = lib.LinearForm(lambda v, w: (1.0 + w.x[1]) * v)
        g = lib.BilinearForm(lambda u, v, w: (1.0 + w.x[1]) * u * v)
        mats = [a.assemble(b), g.assemble(fb)]
        if lib is skfemx:
            mats.append(a.assemble(b, cache=True))
        out.append(([_scipy(M) for M in mats], np.asarray(f.assemble(b)), np.asarray(f.assemble(fb))))
    (As, Fs, Gs), (Ar, Fr, Gr) = out
    for X, Y in zip(As, Ar):
        assert abs(X - Y).max() <= 1e-12 * abs(X).max()
    # the cached pattern holds the same values, bit for bit
    assert (Ar[2] - Ar[0]).nnz == 0
    assert np.allclose(Fs, Fr, rtol=1e-11, atol=1e-14) and np.allclose(Gs, Gr, rtol=1e-11, atol=1e-14)
