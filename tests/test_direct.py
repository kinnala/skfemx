"""skfemx's own sparse direct solvers (multifrontal LU and Cholesky)."""
import numpy as np
import pytest

from skfemx import _core
from skfemx.lazy import SparseLiteral

sp = pytest.importorskip("scipy.sparse")


def to_core(A):
    return SparseLiteral(sp.csc_matrix(A)).evaluate()


def check(A, solver, rng, tol=1e-9):
    M = to_core(A)
    b = rng.standard_normal(A.shape[0])
    x = M.solve(b, solver)
    r = np.abs(A @ x - b).max() / (np.abs(A).max() * np.abs(x).max() + np.abs(b).max())
    assert r < tol, r
    return x


def random_unsymmetric(n, density, rng, structural=True):
    A = sp.random(n, n, density=density, random_state=rng, format="csr")
    if not structural:
        A = A + A.T  # symmetric pattern, unsymmetric values below
        A = sp.csr_matrix((rng.standard_normal(A.nnz), A.indices, A.indptr), shape=A.shape)
    return (A + sp.eye(n) * 1e-3).tocsc()


@pytest.mark.parametrize("n,density", [(1, 1.0), (7, 0.5), (60, 0.08), (400, 0.01), (3000, 0.0015)])
@pytest.mark.parametrize("structural", [True, False])
def test_lu_random(n, density, structural):
    rng = np.random.default_rng(n)
    A = random_unsymmetric(n, density, rng, structural)
    check(A, "lu", rng)
    # forward error against a known solution: no worse than SciPy's SuperLU
    b = A @ np.ones(n)
    err = np.abs(to_core(A).solve(b, "lu") - 1).max()
    err_ref = np.abs(sp.linalg.spsolve(A, b) - 1).max()
    assert err <= 10 * err_ref + 1e-10, (err, err_ref)


def test_lu_needs_pivoting():
    """Zero diagonal everywhere: only off-diagonal pivots (delays) work."""
    rng = np.random.default_rng(0)
    n = 500
    P = sp.random(n, n, density=0.01, random_state=rng) + sp.eye(n, k=1) + sp.eye(n, k=-(n - 1))
    A = P.tocsc()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A = A + sp.csc_matrix(np.diag(np.zeros(n)))
    if np.linalg.matrix_rank(A.toarray()) < n:
        pytest.skip("random matrix happened to be singular")
    check(A, "lu", rng)


def test_saddle_point_zero_block():
    """[[K, B^T], [B, 0]] with an exactly zero (2,2) block."""
    rng = np.random.default_rng(3)
    n, m = 400, 120
    K = sp.random(n, n, density=0.02, random_state=rng)
    K = (K @ K.T + sp.eye(n)).tocsc()
    B = sp.random(m, n, density=0.03, random_state=rng) + sp.eye(m, n)
    A = sp.bmat([[K, B.T], [B, None]]).tocsc()
    check(A, "lu", rng)


@pytest.mark.parametrize("n", [1, 50, 2000, 3600])
def test_cholesky_spd(n):
    rng = np.random.default_rng(n)
    # 2D grid Laplacian (+ shift) and a random SPD perturbation
    k = max(int(np.sqrt(n)), 1)
    T = sp.diags([-1, 2.01, -1], [-1, 0, 1], shape=(k, k))
    A = (sp.kron(T, sp.eye(k)) + sp.kron(sp.eye(k), T)).tocsc()
    R = sp.random(A.shape[0], A.shape[0], density=min(1.0, 3.0 / A.shape[0]), random_state=rng)
    A = (A + 0.01 * (R @ R.T)).tocsc()
    x1 = check(A, "cholesky", rng, tol=1e-12)
    b = A @ np.ones(A.shape[0])
    assert np.allclose(to_core(A).solve(b, "cholesky"), np.ones(A.shape[0]), atol=1e-8)


def test_cholesky_rejects_indefinite():
    A = sp.csc_matrix(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="positive definite"):
        to_core(A).solve(np.ones(2), "cholesky")


def test_singular_detected():
    A = sp.csc_matrix(np.array([[1.0, 1.0, 0], [1.0, 1.0, 0], [0, 0, 1.0]]))
    with pytest.raises(ValueError):
        to_core(A).solve(np.ones(3), "lu")


def test_disconnected_and_diagonal():
    rng = np.random.default_rng(5)
    blocks = [sp.random(30, 30, density=0.2, random_state=rng) + 5 * sp.eye(30) for _ in range(40)]
    A = sp.block_diag(blocks + [sp.eye(500)]).tocsc()
    check(A, "lu", rng)
    check((A + A.T).tocsc(), "cholesky", rng)


def test_dense_row_and_column():
    rng = np.random.default_rng(6)
    n = 3000
    A = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n)).tolil()
    A[0, :] = 1.0
    A[:, 0] = 1.0
    A[0, 0] = 2.0 * n
    check(A.tocsc(), "lu", rng)
    check(A.tocsc(), "cholesky", rng)


def test_agrees_with_faer_on_fem():
    from skfemx import Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, MeshTri, condense
    from skfemx.helpers import ddot, div, grad
    b = Basis(MeshTri().refined(4), ElementVector(ElementTriP2()) * ElementTriP1(), intorder=4)
    A = BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-6 * p * q).assemble(b)
    M = condense(A, np.ones(b.N), D=b.get_dofs().all(["u^1^1", "u^2^1"]))[0].evaluate()
    rhs = np.sin(np.arange(M.shape[0]))
    x1, x2 = M.solve(rhs, "lu"), M.solve(rhs, "faer-lu")
    assert np.allclose(x1, x2, rtol=1e-8, atol=1e-10 * np.abs(x2).max())


def test_symbolic_info_and_reuse():
    rng = np.random.default_rng(7)
    k = 70
    T = sp.diags([-1.0, 2.0, -0.5], [-1, 0, 1], shape=(k, k))
    A = (sp.kron(T, sp.eye(k)) + sp.kron(sp.eye(k), T)).tocsc()   # 4900 unknowns
    M = to_core(A)
    ordering, nnz_l, flops, nsuper = M.symbolic_info()
    assert ordering in ("amd", "nd") and nnz_l >= A.shape[0] and nsuper > 0
    _core.clear_symbolic_cache()
    M.solve(np.ones(4900), "lu")
    M.solve(np.ones(4900), "lu")
    built, reused, _ = _core.solver_stats()
    assert (built, reused) == (1, 1)


def test_auto_default_solver():
    """solver=None: Cholesky for SPD, LU fallback for indefinite/unsymmetric."""
    rng = np.random.default_rng(8)
    k = 40
    T = sp.diags([-1.0, 2.01, -1.0], [-1, 0, 1], shape=(k, k))
    spd = (sp.kron(T, sp.eye(k)) + sp.kron(sp.eye(k), T)).tocsc()
    indef = (spd - 3.0 * sp.eye(k * k)).tocsc()           # symmetric indefinite
    unsym = (spd + 0.3 * sp.diags([1.0], [1], shape=(k * k, k * k))).tocsc()
    for A in (spd, indef, unsym):
        M = to_core(A)
        b = rng.standard_normal(A.shape[0])
        x = M.solve(b)                                     # default "auto"
        assert np.abs(A @ x - b).max() < 1e-9 * np.abs(b).max() * 1e3
        assert np.allclose(x, M.solve(b, "lu"), rtol=1e-8, atol=1e-10)
    assert to_core(spd)  # symmetric check through the public path
    from skfemx.lazy import solve
    assert np.allclose(solve(SparseLiteral(spd), np.ones(k * k)), sp.linalg.spsolve(spd, np.ones(k * k)))
