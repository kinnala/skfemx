"""ILU preconditioners, GMRES and BiCGStab, the Krylov API
(solver_iter_krylov, SciPy functions) and the symmetric generalized
eigensolvers (solve_eigen, solver_eigen_sym, solver_eigen); SciPy as the oracle where
installed."""

import warnings

import numpy as np
import pytest

import skfemx as fx
from skfemx import _core
from skfemx.helpers import ddot, div, dot, eye, grad, sym_grad, trace


def convdiff(nref, eps=1e-2):
    """An unsymmetric convection-diffusion system."""
    b = fx.Basis(fx.MeshTri().refined(nref), fx.ElementTriP1())
    a = fx.BilinearForm(lambda u, v, w: eps * dot(grad(u), grad(v)) + (grad(u)[0] + 0.5 * grad(u)[1]) * v)
    f = fx.LinearForm(lambda v, w: 1.0 * v)
    A, rhs = fx.condense(a.assemble(b), f.assemble(b), D=b.get_dofs(), expand=False)
    return A.evaluate(), np.asarray(rhs)


def stokes(nref):
    """Taylor-Hood Stokes: symmetric indefinite with a zero block, the
    pressure numbered between the velocities (composite basis)."""
    b = fx.Basis(fx.MeshTri().refined(nref), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
    st = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q)
    rhs = fx.LinearForm(lambda v, q, w: v[1] * w.x[0]).assemble(b)
    D = np.concatenate([np.asarray(b.get_dofs().all(["u^1^1", "u^2^1"])), [b.split_indices()[1][0]]])
    A, r = fx.condense(st.assemble(b), rhs, D=D, expand=False)
    return A.evaluate(), np.asarray(r), len(b.split_indices()[1]) - 1


# -- ILU ---------------------------------------------------------------------------
def test_ilu_kinds():
    A, rhs = convdiff(4)
    exact = A.solve(rhs, "lu")
    f0 = fx.build_pc_ilu(A, drop_tol=None, fill_factor=None)
    ft = fx.build_pc_ilu(A)
    assert f0.nnz == A.nnz  # ILU(0): the pattern of A (which has its diagonal)
    assert ft.nnz > f0.nnz and ft.shifted == 0 and ft.factor.moved == 0
    # a nearly exact factorization: one application nearly solves the system
    assert np.linalg.norm(ft.solve(rhs) - exact) < 1e-3 * np.linalg.norm(exact)
    assert "ILU(0)" in repr(f0) and "ILUT" in repr(ft)
    with pytest.raises(ValueError, match="square"):
        _core.SparseMatrix.from_triplets(2, 3, [0], [0], [1.0]).ilu()


def test_ilu_saddle_point():
    A, rhs, npres = stokes(3)
    f = fx.build_pc_ilu(A)
    # the rows of the zero block are factored last: no pivot needs a shift
    assert f.factor.moved == npres and f.shifted == 0
    sv = fx.solver_iter_krylov("gmres", M=f, rtol=1e-10)
    x = fx.solve(A, rhs, solver=sv)
    exact = A.solve(rhs, "lu")
    assert sv.last_info["converged"] and sv.last_info["iterations"] < 40
    assert np.linalg.norm(x - exact) < 1e-7 * np.linalg.norm(exact)


# -- Krylov solvers -------------------------------------------------------------------
@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
@pytest.mark.parametrize("M", ["ilut", "ilu0", "diag", None])
def test_unsymmetric(method, M):
    A, rhs = convdiff(5)
    exact = A.solve(rhs, "lu")
    pc = {"ilut": fx.build_pc_ilu(A), "ilu0": fx.build_pc_ilu(A, None, None), "diag": "diag", None: None}[M]
    sv = fx.solver_iter_krylov(method, M=pc, rtol=1e-10, maxiter=5000)
    x = fx.solve(A, rhs, solver=sv)
    assert sv.last_info["converged"], sv.last_info
    assert sv.last_info["residual"] <= 1e-10
    assert np.linalg.norm(x - exact) < 1e-7 * np.linalg.norm(exact)
    # solve-time keywords override the settings, as scikit-fem's solve(..., M=...)
    y = fx.solve(A, rhs, solver=fx.solver_iter_krylov(method, rtol=1e-10, maxiter=5000), M=pc)
    assert np.array_equal(x, y)


def test_cg_with_ilu_and_names():
    b = fx.Basis(fx.MeshTri().refined(5), fx.ElementTriP2())
    lap = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
    A, rhs = fx.condense(lap.assemble(b), fx.LinearForm(lambda v, w: 1.0 * v).assemble(b), D=b.get_dofs(),
                         expand=False)
    A = A.evaluate()
    exact = A.solve(np.asarray(rhs), "cholesky")
    its = {}
    for name, M in [("diag", "diag"), ("ilu", fx.build_pc_ilu(A)), ("ilu0", fx.build_pc_ilu(A, None, None))]:
        sv = fx.solver_iter_pcg(M=M, rtol=1e-10)
        x = fx.solve(A, rhs, solver=sv)
        its[name] = sv.last_info["iterations"]
        assert np.linalg.norm(x - exact) < 1e-7 * np.linalg.norm(exact)
    assert its["ilu"] < its["ilu0"] < its["diag"]
    for name in ("gmres", "bicgstab", "cg"):
        assert np.allclose(fx.solve(A, rhs, solver=name), exact, rtol=0, atol=1e-6 * np.abs(exact).max())
    with pytest.raises(ValueError, match="unknown Krylov method"):
        fx.solver_iter_krylov("qmr")
    with pytest.raises(TypeError, match="cannot be used"):
        fx.solve(A, rhs, solver=fx.solver_iter_krylov("gmres", M=np.eye(3)))


def test_gmres_restart_and_not_converged():
    A, rhs = convdiff(5)
    sv = fx.solver_iter_krylov("gmres", M=None, restart=5, maxiter=3)
    with pytest.warns(RuntimeWarning, match="did not converge in 15 iterations"):
        x = fx.solve(A, rhs, solver=sv)
    assert not sv.last_info["converged"] and np.all(np.isfinite(x))
    assert not np.any(fx.solve(A, np.zeros(len(rhs)), solver="gmres"))


def test_iteration_counts_vs_scipy():
    spla = pytest.importorskip("scipy.sparse.linalg")
    for nref in (5, 6):
        A, rhs = convdiff(nref)
        S = fx.lazy.as_lazy_matrix(A).to_scipy().tocsc()
        P = spla.spilu(S, drop_tol=1e-4, fill_factor=20)
        count = [0]
        spla.gmres(S, rhs, M=spla.LinearOperator(S.shape, P.solve), rtol=1e-10, restart=20,
                   callback=lambda r: count.__setitem__(0, count[0] + 1), callback_type="pr_norm")
        sv = fx.solver_iter_krylov("gmres", M=fx.build_pc_ilu(A), rtol=1e-10)
        fx.solve(A, rhs, solver=sv)
        assert sv.last_info["iterations"] <= count[0] + 3, (sv.last_info, count)


def test_scipy_functions():
    spla = pytest.importorskip("scipy.sparse.linalg")
    A, rhs = convdiff(4)
    exact = A.solve(rhs, "lu")
    # cg/gmres/bicgstab of SciPy run in Rust
    sv = fx.solver_iter_krylov(spla.gmres, M=fx.build_pc_ilu(A), rtol=1e-10)
    assert sv._in_rust and sv.method == "gmres"
    x = fx.solve(A, rhs, solver=sv)
    assert isinstance(sv.last_info["iterations"], int)
    assert np.linalg.norm(x - exact) < 1e-7 * np.linalg.norm(exact)
    # others in SciPy, with skfemx's preconditioners
    sv = fx.solver_iter_krylov(spla.lgmres, M=fx.build_pc_ilu(A), rtol=1e-10)
    assert not sv._in_rust
    x = fx.solve(A, rhs, solver=sv)
    assert sv.last_info["converged"] and sv.last_info["iterations"] is None
    assert np.linalg.norm(x - exact) < 1e-7 * np.linalg.norm(exact)


def test_ex30_schur_complement():
    """scikit-fem's ex30 without asm/complement_dofs: CG with ILU for the
    velocity, MINRES (SciPy) on the matrix-free Schur complement with the
    diagonal of the pressure mass matrix as preconditioner."""
    spla = pytest.importorskip("scipy.sparse.linalg")
    from skfemx.models.poisson import mass, vector_laplace
    from skfemx.models.general import divergence
    mesh = fx.MeshQuad.init_tensor(*(np.linspace(-.5, .5, 2 ** 4),) * 2)
    basis = {"u": fx.Basis(mesh, fx.ElementVector(fx.ElementQuad2()), intorder=3),
             "p": fx.Basis(mesh, fx.ElementQuad1(), intorder=3)}
    A = vector_laplace.assemble(basis["u"])
    B = -divergence.assemble(basis["u"], basis["p"])
    f = fx.LinearForm(lambda v, w: w.x[0] * v[1]).assemble(basis["u"])
    D = basis["u"].get_dofs()
    Aint = fx.condense(A, D=D, expand=False)
    solver = fx.solver_iter_pcg(M=fx.build_pc_ilu(Aint), rtol=1e-12)
    I = np.setdiff1d(np.arange(basis["u"].N), np.asarray(D))
    Bs, fv = fx.lazy.as_lazy_matrix(B).to_scipy(), np.asarray(f)

    def flow(pressure):
        velocity = basis["u"].zeros()
        velocity[I] = fx.solve(Aint, (fv - Bs.T @ pressure)[I], solver=solver)
        return velocity

    def dilatation(pressure):
        return -Bs @ flow(pressure)

    d0 = dilatation(basis["p"].zeros())
    K = spla.LinearOperator((basis["p"].N,) * 2, lambda p: dilatation(p) - d0, dtype=d0.dtype)
    pressure = fx.solve(K, -d0, solver=fx.solver_iter_krylov(spla.minres, rtol=1e-12),
                        M=fx.build_pc_diag(mass.assemble(basis["p"])))
    velocity = flow(pressure)
    # the coupled system, solved directly (the pressure up to a constant)
    big = fx.bmat([[A, B.T], [B, None]])
    rhs = np.concatenate([fv, np.zeros(basis["p"].N)])
    Dall = np.concatenate([np.asarray(D), [basis["u"].N]])
    xd = fx.solve(*fx.condense(big, rhs, D=Dall))
    ud, pd = xd[:basis["u"].N], xd[basis["u"].N:]
    assert np.linalg.norm(velocity - ud) < 1e-6 * np.linalg.norm(ud)
    assert np.linalg.norm((pressure - pressure[0]) - (pd - pd[0])) < 1e-5 * np.linalg.norm(pd - pd[0])


# -- eigenproblems ----------------------------------------------------------------------
def ex03():
    m = (fx.MeshLine(np.linspace(0, 5, 50)) * fx.MeshLine(np.linspace(0, 1, 10))).with_defaults()
    basis = fx.Basis(m, fx.ElementVector(fx.ElementQuad1()), intorder=2)

    def C(T):
        return 2. * T + eye(trace(T), T.shape[0])
    K = fx.BilinearForm(lambda u, v, w: ddot(C(sym_grad(u)), sym_grad(v))).assemble(basis)
    M = fx.BilinearForm(lambda u, v, w: dot(u, v)).assemble(basis)
    return K, M, basis.get_dofs("left")


def test_eigen_condensed():
    K, M, D = ex03()
    out = fx.condense(K, M, D=D)
    assert len(out) == 4 and len(fx.condense(K, M, D=D, expand=False)) == 2
    L, X = fx.solve(*out, solver=fx.solver_eigen_sym(k=6, sigma=0.0))
    AII, MII, x, I = out
    Iv = np.asarray(I)
    assert X.shape == (K.shape[0], 6) and np.all(np.diff(L) >= 0) and L[0] > 0
    assert not np.any(np.delete(X, Iv, axis=0))
    Kd, Md = AII.toarray(), MII.toarray()
    Xi = X[Iv]
    assert np.allclose(Xi.T @ Md @ Xi, np.eye(6), atol=1e-12)
    assert np.allclose(Kd @ Xi, Md @ Xi * L, atol=1e-8 * np.abs(Kd).max())
    # the defaults of scikit-fem: sigma=10, k=5
    L2, _ = fx.solve(AII, MII, solver=fx.solver_eigen_sym())
    assert len(L2) == 5
    ev = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Md), np.linalg.solve(np.linalg.cholesky(Md), Kd).T))
    assert np.allclose(np.sort(L2), np.sort(ev[np.argsort(np.abs(ev - 10))[:5]]), rtol=1e-10)
    # return_eigenvectors=False and solve_eigen directly
    assert np.allclose(fx.solve_eigen(AII, MII, solver=fx.solver_eigen_sym(k=6, sigma=0.0,
                                                                                  return_eigenvectors=False)), L)


def test_eigen_regular_mode_and_errors():
    K, M, D = ex03()
    AII, MII = fx.condense(K, M, D=D, expand=False)
    Kd, Md = AII.toarray(), MII.toarray()
    Lc = np.linalg.cholesky(Md)
    ev = np.linalg.eigvalsh(np.linalg.solve(Lc, np.linalg.solve(Lc, Kd).T))
    L, _ = fx.solve(AII, MII, solver=fx.solver_eigen_sym(k=4, sigma=None, which="LA"))
    assert np.allclose(L, ev[-4:], rtol=1e-10)
    with pytest.raises(ValueError, match="which='SA'"):
        fx.solve(AII, MII, solver=fx.solver_eigen_sym(which="SA"))
    with pytest.raises(TypeError, match="unsupported"):
        fx.solver_eigen_sym(v0=np.ones(3))
    with pytest.raises(ValueError, match="symmetric"):
        fx.solve(_core.SparseMatrix.from_triplets(3, 3, [0, 1, 2, 0], [0, 1, 2, 1], [1.0, 2.0, 3.0, 1.0]),
                 _core.SparseMatrix.from_triplets(3, 3, [0, 1, 2], [0, 1, 2], [1.0, 1.0, 1.0]),
                 solver=fx.solver_eigen(k=1, sigma=0.0))
    with pytest.raises(ValueError, match="k = "):
        fx.solve(AII, MII, solver=fx.solver_eigen_sym(k=AII.shape[0]))
    with pytest.raises(NotImplementedError, match="mode"):
        fx.solve(AII, MII, solver=fx.solver_eigen_sym(mode="buckling"))


def test_eigen_factorization():
    """solver_eigen_sym factors A - sigma M with Cholesky (LU for a shift inside
    the spectrum, where it is indefinite); solver_eigen with LU."""
    K, M, D = ex03()
    AII, MII = fx.condense(K, M, D=D, expand=False)
    out = {}
    for name, sigma in (("sym", 0.0), ("sym", 50.0), ("gen", 0.0)):
        s = (fx.solver_eigen_sym if name == "sym" else fx.solver_eigen)(k=4, sigma=sigma)
        L, X = fx.solve(AII, MII, solver=s)
        assert s.last_info["converged"]
        out[name, sigma] = (L, X, s.last_info["factorization"])
    assert out["sym", 0.0][2] == "cholesky"
    assert out["sym", 50.0][2] == "lu" and out["sym", 50.0][0].min() < 50.0 < out["sym", 50.0][0].max()
    assert out["gen", 0.0][2] == "lu"
    assert np.allclose(out["sym", 0.0][0], out["gen", 0.0][0], rtol=1e-12)
    assert np.allclose(out["sym", 0.0][1], out["gen", 0.0][1], atol=1e-9)
    s = fx.solver_eigen_sym(k=3, sigma=None, which="LA")
    fx.solve(AII, MII, solver=s)
    assert s.last_info["factorization"] == "cholesky of M"


@pytest.mark.parametrize("kw", [dict(k=6, sigma=0.0), dict(k=5, sigma=10.0), dict(k=8, sigma=50.0)])
def test_eigen_vs_scipy(kw):
    spla = pytest.importorskip("scipy.sparse.linalg")
    for K, M, D in (ex03(), _poisson()):
        AII, MII, x, I = fx.condense(K, M, D=D)
        L, X = fx.solve(AII, MII, x, I, solver=fx.solver_eigen_sym(**kw))
        A, B = AII.to_scipy().tocsc(), MII.to_scipy().tocsc()
        Ls, Xs = spla.eigsh(A, M=B, **kw)
        o = np.argsort(Ls)
        Ls, Xs = Ls[o], Xs[:, o]
        assert np.allclose(L, Ls, rtol=1e-8, atol=0)
        Xi = X[np.asarray(I)]
        sgn = np.sign(np.sum(Xi * Xs, axis=0))
        assert np.allclose(Xi, Xs * sgn, rtol=0, atol=1e-8 * np.abs(Xs).max())


def _poisson():
    b = fx.Basis(fx.MeshTet().refined(2), fx.ElementTetP2())
    K = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    M = fx.BilinearForm(lambda u, v, w: u * v).assemble(b)
    return K, M, b.get_dofs()


def test_scikit_fem_callable_eigen_solver():
    sp = pytest.importorskip("scipy.sparse")
    K, M, D = ex03()
    AII, MII = fx.condense(K, M, D=D, expand=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        L, X = fx.solver_eigen_sym(k=3, sigma=0.0)(sp.csr_matrix(AII.to_scipy()), sp.csr_matrix(MII.to_scipy()))
    assert L.shape == (3,) and X.shape == (AII.shape[0], 3)
