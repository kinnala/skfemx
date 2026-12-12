"""skfemx's sparse direct solvers against reference solutions.

Small systems are checked against ``numpy.linalg.solve`` (runs everywhere,
Pyodide included); larger ones against ``scipy.sparse.linalg.spsolve`` when
SciPy is installed.
"""
import numpy as np
import pytest

import skfemx as fx
from skfemx import _core
from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace

laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
elast = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))
stokes = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-6 * p * q)


def poisson(mesh, elem):
    b = fx.Basis(mesh, elem)
    return fx.condense(laplace.assemble(b), np.ones(b.N), D=b.get_dofs())[0].evaluate()


def elasticity(mesh, elem):
    b = fx.Basis(mesh, fx.ElementVector(elem))
    return fx.condense(elast.assemble(b), np.ones(b.N), D=b.get_dofs())[0].evaluate()


def stokes_tri(k):
    b = fx.Basis(fx.MeshTri().refined(k), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1(), intorder=4)
    A = stokes.assemble(b)
    return fx.condense(A, np.ones(b.N), D=b.get_dofs().all(["u^1^1", "u^2^1"]))[0].evaluate()


def rel_residual(A, x, b):
    r = np.abs(A @ x - b).max()
    return r / (np.abs(A).max() * np.abs(x).max() + np.abs(b).max())


SMALL = {
    "poisson P1 tri": (lambda: poisson(fx.MeshTri().refined(4), fx.ElementTriP1()), True),
    "poisson P2 tet": (lambda: poisson(fx.MeshTet().refined(2), fx.ElementTetP2()), True),
    "elasticity Q1 hex": (lambda: elasticity(fx.MeshHex().refined(2), fx.ElementHex1()), True),
    "stokes P2-P1 tri": (lambda: stokes_tri(2), False),
}


@pytest.mark.parametrize("name", list(SMALL))
def test_small_against_numpy(name):
    build, spd = SMALL[name]
    M = build()
    A = M.toarray()
    b = np.sin(np.arange(A.shape[0]) + 1.0)
    ref = np.linalg.solve(A, b)
    for method in ("lu", "auto") + (("cholesky",) if spd else ()):
        x = M.solve(b, method)
        assert rel_residual(A, x, b) < 1e-12, method
        assert np.allclose(x, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max()), method


def test_cholesky_rejects_indefinite():
    with pytest.raises(Exception, match="positive definite"):
        stokes_tri(2).solve(np.ones(stokes_tri(2).shape[0]), "cholesky")


def test_unknown_method():
    M = poisson(fx.MeshTri().refined(2), fx.ElementTriP1())
    with pytest.raises(Exception, match="'auto', 'lu' or 'cholesky'"):
        M.solve(np.ones(M.shape[0]), "faer-lu")


@pytest.mark.parametrize("name", ["stokes P2-P1 tri r4", "poisson P2 tri r5", "elasticity P2 tet r2"])
def test_large_against_spsolve(name):
    sp = pytest.importorskip("scipy.sparse")
    spla = pytest.importorskip("scipy.sparse.linalg")
    if name.startswith("stokes"):
        M, spd = stokes_tri(4), False
    elif name.startswith("poisson"):
        M, spd = poisson(fx.MeshTri().refined(5), fx.ElementTriP2()), True
    else:
        M, spd = elasticity(fx.MeshTet().refined(2), fx.ElementTetP2()), True
    data, indices, indptr = M.csc()
    A = sp.csc_matrix((data, indices, indptr), shape=M.shape)
    b = np.sin(np.arange(A.shape[0]) + 1.0)
    ref = spla.spsolve(A, b)
    for method in ("lu", "auto") + (("cholesky",) if spd else ()):
        x = M.solve(b, method)
        assert rel_residual(A, x, b) < 1e-12, method
        assert np.allclose(x, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max()), method


# ------------------------------------------------------------ AMD ordering --

def grid_with_dense_rows(k, ndense):
    """5-point Laplacian on a k x k grid plus `ndense` rows/columns coupled to
    every unknown; SPD by diagonal dominance."""
    n = k * k
    rows, cols, vals = [], [], []

    def add(i, j, v):
        rows.append(i), cols.append(j), vals.append(v)

    for i in range(k):
        for j in range(k):
            v = i * k + j
            add(v, v, 4.0 + ndense)
            for di, dj in ((1, 0), (0, 1)):
                if i + di < k and j + dj < k:
                    u = (i + di) * k + j + dj
                    add(v, u, -1.0), add(u, v, -1.0)
    for d in range(ndense):
        r = n + d
        add(r, r, 2.0 * n)
        for v in range(n):
            add(r, v, 1.0), add(v, r, 1.0)
    return _core.SparseMatrix.from_triplets(n + ndense, n + ndense, rows, cols, vals), n


@pytest.fixture
def amd_only(monkeypatch):
    monkeypatch.setenv("SKFEMX_ORDERING", "amd")
    _core.clear_symbolic_cache()
    yield
    _core.clear_symbolic_cache()


@pytest.mark.parametrize("name", ["poisson P2 tri", "elasticity P2 tet", "stokes P2-P1 tri", "grid + dense rows"])
def test_amd_path(amd_only, name):
    if name == "grid + dense rows":
        M, n = grid_with_dense_rows(60, 3)
        spd = True
    elif name == "poisson P2 tri":
        M, spd = poisson(fx.MeshTri().refined(5), fx.ElementTriP2()), True
    elif name == "elasticity P2 tet":
        M, spd = elasticity(fx.MeshTet().refined(2), fx.ElementTetP2()), True
    else:
        M, spd = stokes_tri(4), False
    N = M.shape[0]
    ordering, nnz_l, flops, nsuper = M.symbolic_info()
    assert ordering == "amd"
    assert N <= nnz_l <= N * (N + 1) // 2 and flops > 0 and nsuper > 0
    perm = np.array(M.amd_order())
    assert np.array_equal(np.sort(perm), np.arange(N))
    if name == "grid + dense rows":
        # dense rows are eliminated last
        assert set(perm[-3:]) == {n, n + 1, n + 2}
    data = M.csc()[0]
    b = np.cos(np.arange(N) + 0.5)

    amax = np.abs(data).max()
    for method in ("lu", "auto") + (("cholesky",) if spd else ()):
        x = M.solve(b, method)
        r = np.abs(M.matvec(x) - b).max() / (amax * np.abs(x).max() + np.abs(b).max())
        assert r < 1e-12, (method, r)


def test_amd_order_edge_cases():
    # empty matrix, diagonal only (isolated vertices), two disconnected blocks
    E = _core.SparseMatrix.from_triplets(0, 0, [], [], [])
    assert E.amd_order() == []
    D = _core.SparseMatrix.from_triplets(5, 5, list(range(5)), list(range(5)), [1.0] * 5)
    assert sorted(D.amd_order()) == list(range(5))
    rows = [0, 1, 0, 1, 2, 3, 2, 3]
    cols = [0, 1, 1, 0, 2, 3, 3, 2]
    B = _core.SparseMatrix.from_triplets(4, 4, rows, cols, [2.0, 2.0, -1.0, -1.0] * 2)
    assert sorted(B.amd_order()) == list(range(4))
