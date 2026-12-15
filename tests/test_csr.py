"""CSR storage: conversions, sparse operations against scipy, and solver
results unchanged by the switch from CSC."""

import numpy as np
import pytest

import skfemx as fx
from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace
from skfemx.lazy import as_lazy_matrix

sp = pytest.importorskip("scipy.sparse")

laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + (1.0 + w.x[0]) * u * v)
advect = fx.BilinearForm(lambda u, v, w: grad(u)[0] * v + 0.1 * dot(grad(u), grad(v)))
stokes = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q)


def matrices():
    """(name, skfemx matrix) for a few patterns, symmetric and not."""
    out = []
    b = fx.Basis(fx.MeshTri().refined(4), fx.ElementTriP2())
    out.append(("tri P2", laplace.assemble(b).evaluate()))
    out.append(("tri P2 cached", laplace.assemble(b, cache=True).evaluate()))
    out.append(("tri P2 advection", advect.assemble(b).evaluate()))
    bt = fx.Basis(fx.MeshTet().refined(2), fx.ElementVector(fx.ElementTetP1()))
    el = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))
    out.append(("tet P1 elasticity", el.assemble(bt).evaluate()))
    bs = fx.Basis(fx.MeshTri().refined(3), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
    out.append(("stokes", stokes.assemble(bs).evaluate()))
    return out


def scipy_of(M):
    return as_lazy_matrix(M).to_scipy()


@pytest.mark.parametrize("name, M", matrices())
def test_csr_arrays_and_to_scipy(name, M):
    A = scipy_of(M)
    assert A.format == "csr"
    d, i, p = M.csr()
    assert i.dtype == np.int32 and p.dtype == np.int32     # scipy's default index type
    assert np.array_equal(A.indptr, p) and np.array_equal(A.indices, i) and np.array_equal(A.data, d)
    # sorted, duplicate-free rows
    B = A.copy()
    B.sum_duplicates()
    B.sort_indices()
    assert B.nnz == A.nnz and np.array_equal(B.indices, A.indices)
    # the CSC view (through the transpose) is the same matrix, bit for bit
    dc, ic, pc = M.csc()
    C = sp.csc_matrix((dc, ic, pc), shape=M.shape)
    assert (abs(C - A) > 0).nnz == 0 and C.nnz == A.nnz
    assert np.array_equal(M.toarray(), A.toarray())
    # other formats go through asformat
    assert as_lazy_matrix(M).to_scipy("coo").format == "coo"


@pytest.mark.parametrize("name, M", matrices())
def test_operations_match_scipy(name, M):
    A = scipy_of(M)
    n, m = A.shape
    rng = np.random.default_rng(0)
    x = rng.standard_normal(m)
    # each y[i] is one sequential sum over the sorted row: the same as
    # summing the row in column order
    y = M.matvec(x)
    yr = np.array([np.sum(A.data[A.indptr[k]:A.indptr[k + 1]] * x[A.indices[A.indptr[k]:A.indptr[k + 1]]])
                   for k in range(n)])
    assert np.allclose(y, A @ x, rtol=1e-13, atol=1e-13 * np.abs(A @ x).max())
    assert np.allclose(y, yr, rtol=1e-14, atol=1e-14 * np.abs(yr).max())
    eq = lambda P, Q: abs(scipy_of(P) - Q).max() <= 1e-15 * max(abs(Q).max(), 1.0)
    assert eq(M.transpose(), A.T.tocsr())
    assert eq(M.add(M.transpose(), 2.0, -0.5), (2.0 * A - 0.5 * A.T).tocsr())
    assert eq(M.scale(-3.0), -3.0 * A)
    rows = np.sort(rng.choice(n, n // 2, replace=False))
    cols = np.sort(rng.choice(m, m // 3, replace=False))
    assert eq(M.submatrix(rows.tolist(), cols.tolist()), A[rows][:, cols])
    perm = rng.permutation(m)[: m // 2]                     # unsorted columns
    S = M.submatrix(rows.tolist(), perm.tolist())
    assert eq(S, A[rows][:, perm])
    assert np.all(np.diff(scipy_of(S).indices[: scipy_of(S).indptr[1]]) > 0)
    Bm = fx.bmat([[M, None], [M.transpose(), M.transpose()]]).evaluate()
    assert eq(Bm, sp.bmat([[A, None], [A.T, A.T]]).tocsr())


def test_condense_matches_scipy():
    b = fx.Basis(fx.MeshTri().refined(4), fx.ElementTriP2())
    A = laplace.assemble(b)
    f = np.sin(np.arange(b.N))
    x0 = np.cos(np.arange(b.N))
    D = b.get_dofs()
    AII, bI, _, I = fx.condense(A, f, x=x0, D=D)
    As = A.to_scipy()
    Iv = np.asarray(I.evaluate())
    Dv = np.setdiff1d(np.arange(b.N), Iv)
    ref = As[Iv][:, Iv]
    assert abs(AII.to_scipy() - ref).max() <= 1e-15 * abs(ref).max()
    bref = f[Iv] - As[Iv][:, Dv] @ x0[Dv]
    assert np.allclose(np.asarray(bI), bref, rtol=1e-13, atol=1e-13)


def test_from_triplets_sums_duplicates_in_order():
    from skfemx import _core
    rows = [2, 0, 2, 1, 2, 0]
    cols = [1, 0, 1, 2, 0, 0]
    vals = [1.0, 2.0, 1e-16, 3.0, 4.0, 5.0]
    M = _core.SparseMatrix.from_triplets(3, 3, rows, cols, vals)
    d, i, p = M.csr()
    assert p.tolist() == [0, 1, 2, 4] and i.tolist() == [0, 2, 0, 1]
    assert d.tolist() == [2.0 + 5.0, 3.0, 4.0, 1.0 + 1e-16]


def test_solver_results_unchanged_by_csr():
    """Ordering, symbolic analysis and LU pivoting on recorded matrices
    (structural patterns, explicit zeros included); the analysis of A and of
    A^T agree."""
    bs = fx.Basis(fx.MeshTri().refined(4), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
    A = stokes.assemble(bs)
    M = fx.condense(A, np.sin(np.arange(bs.N) + 1.0), D=bs.get_dofs().all(["u^1^1", "u^2^1"]))[0].evaluate()
    info = M.symbolic_info()
    assert (info[0], info[1], info[3]) == ("amd", 119507, 174)
    assert M.lu_delayed() == 1
    T = M.transpose()
    assert T.symbolic_info() == info
    assert T.amd_order() == M.amd_order()
    b2 = fx.Basis(fx.MeshTet().refined(2), fx.ElementTetP2())
    P = fx.condense(fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b2), D=b2.get_dofs()).evaluate()
    info = P.symbolic_info()
    assert (info[0], info[1], info[3]) == ("amd", 9576, 18)
    # solutions: LU and Cholesky against scipy (the Stokes system above has
    # a constant pressure mode; a small pressure term makes it regular)
    spla = pytest.importorskip("scipy.sparse.linalg")
    reg = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-6 * p * q)
    R = fx.condense(reg.assemble(bs), np.ones(bs.N), D=bs.get_dofs().all(["u^1^1", "u^2^1"]))[0].evaluate()
    for Mx, methods in ((R, ("lu", "auto")), (P, ("lu", "cholesky", "auto"))):
        S = scipy_of(Mx)
        rhs = np.cos(np.arange(S.shape[0]) + 0.5)
        ref = spla.spsolve(S.tocsc(), rhs)

        normS = abs(S).sum(axis=0).max()   # 1-norm
        for meth in methods:
            x = Mx.solve(rhs, meth)
            # backward error: what a stable solver guarantees for any matrix
            assert np.linalg.norm(S @ x - rhs, 1) <= 1e-14 * normS * np.linalg.norm(x, 1), meth
            # forward error against scipy only for the well-conditioned P
            # (R's condition number is ~3e9, so solvers may differ by ~1e-7)
            if Mx is P:
                assert np.linalg.norm(x - ref) <= 1e-10 * np.linalg.norm(ref), meth


def test_pattern_is_structural():
    """The assembled pattern is the full element blocks, explicit zeros
    included, with or without cache=True: it does not depend on the values
    (entries that vanish by symmetry or by rounding, the scale of the form,
    the position of the mesh, the thread count)."""
    m0 = fx.MeshTri.init_sqsymmetric().refined(3)
    pats = []
    for shift, c in [(0.0, 1.0), (0.0, 3.7), (0.0, 1e-8), (0.1234, 1.0), (1e3 + 0.1, 1.0)]:
        b = fx.Basis(fx.MeshTri(m0.p + shift, m0.t), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
        f = fx.BilinearForm(lambda u, p, v, q, w: c * (ddot(grad(u), grad(v)) - div(v) * p - div(u) * q))
        for cache in (False, True):
            _, i, p = f.assemble(b, cache=cache).evaluate().csr()
            pats.append((np.asarray(i).tobytes(), np.asarray(p).tobytes()))
    assert len(set(pats)) == 1
    # a coefficient that is zero keeps its entries
    b = fx.Basis(m0, fx.ElementTriP1())
    z = fx.BilinearForm(lambda u, v, w: 0.0 * dot(grad(u), grad(v)) + 0.0 * u * v).assemble(b).evaluate()
    o = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v).assemble(b).evaluate()
    assert z.nnz == o.nnz and not np.asarray(z.csr()[0]).any()


def test_saddle_point_lu_independent_of_cache():
    """A Taylor-Hood Stokes system factors with the same analysis and pivots
    whether assembled with or without cache=True. (Dropping the explicit
    zeros made the LU of this system delay most of its pivots: 20 times the
    work on 150k unknowns.)"""
    b = fx.Basis(fx.MeshTri.init_sqsymmetric().refined(5), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1(),
                 intorder=4)
    f = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q)
    D = b.get_dofs().all(["u^1^1", "u^2^1"])
    out = []
    for cache in (False, True):
        M = fx.condense(f.assemble(b, cache=cache), np.ones(b.N), D=D)[0].evaluate()
        M.solve(np.ones(M.shape[0]), "lu")
        out.append((M.nnz, M.symbolic_info(), M.lu_delayed()))
    assert out[0] == out[1]
    # few delayed pivots relative to the unknowns
    assert out[0][2] < 0.2 * M.shape[0]
