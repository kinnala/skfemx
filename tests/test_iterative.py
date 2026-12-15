"""Conjugate gradients (Jacobi-preconditioned) in the Rust core."""
import warnings

import numpy as np
import pytest

import skfemx as fx
from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace

laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
load = fx.LinearForm(lambda v, w: (1.0 + w.x[0]) * v)
elast = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))

PROBLEMS = [
    ("tri P1", lambda: fx.Basis(fx.MeshTri().refined(5), fx.ElementTriP1()), laplace),
    ("tri P2", lambda: fx.Basis(fx.MeshTri().refined(4), fx.ElementTriP2()), laplace),
    ("tet P1", lambda: fx.Basis(fx.MeshTet().refined(3), fx.ElementTetP1()), laplace),
    ("tet P2", lambda: fx.Basis(fx.MeshTet().refined(2), fx.ElementTetP2()), laplace),
    ("hex Q1 elasticity", lambda: fx.Basis(fx.MeshHex().refined(3), fx.ElementVector(fx.ElementHex1())), elast),
]


def system(b, form):
    f = load.assemble(b) if b.elem.__class__.__name__ != "ElementVector" else np.ones(b.N)
    return fx.condense(form.assemble(b), f, D=b.get_dofs())


@pytest.mark.parametrize("name, basis, form", PROBLEMS)
def test_matches_cholesky(name, basis, form):
    b = basis()
    sys_ = system(b, form)
    rtol = 1e-8
    sv = fx.solver_iter_pcg(rtol=rtol)
    x = fx.solve(*sys_, solver=sv)
    xd = fx.solve(*sys_, solver="cholesky")
    info = sv.last_info
    assert info["converged"] and 0 < info["iterations"] < 10 * b.N and info["residual"] <= rtol
    assert np.linalg.norm(x - xd) <= 10 * rtol * np.linalg.norm(xd)
    # true residual of the condensed system
    AII, bI = sys_[0].evaluate(), np.asarray(sys_[1])
    y = x[np.asarray(sys_[3].evaluate())]
    assert np.linalg.norm(bI - AII.matvec(y)) <= 2 * rtol * np.linalg.norm(bI)
    # the string shorthand is the same solver with default settings
    assert np.array_equal(fx.solve(*sys_, solver="cg"), fx.solve(*sys_, solver=fx.solver_iter_pcg()))


def test_jacobi_helps_with_strongly_varying_coefficients():
    b = fx.Basis(fx.MeshTri().refined(5), fx.ElementTriP1())
    # coefficient from 1 to 10001 across the domain
    jump = fx.BilinearForm(lambda u, v, w: (1.0 + 1e4 * w.x[0] ** 8) * dot(grad(u), grad(v)))
    sys_ = fx.condense(jump.assemble(b), load.assemble(b), D=b.get_dofs())
    its = {}
    for pc in ("diag", None):
        sv = fx.solver_iter_pcg(M=pc, rtol=1e-8)
        fx.solve(*sys_, solver=sv)
        assert sv.last_info["converged"]
        its[pc] = sv.last_info["iterations"]
    assert its["diag"] < its[None]


def test_warm_start_exact_solution_converges_immediately():
    b = fx.Basis(fx.MeshTet().refined(3), fx.ElementTetP1())
    sys_ = system(b, laplace)
    xd = fx.solve(*sys_, solver="cholesky")
    sv = fx.solver_iter_pcg(rtol=1e-8, x0=xd)              # full length: restricted to the free dofs
    x = fx.solve(*sys_, solver=sv)
    assert sv.last_info["iterations"] == 0 and np.array_equal(x, xd)


def test_newton_warm_start_needs_fewer_iterations():
    """Minimal surface (convex energy, SPD Jacobian). Each Newton step solves
    J x_new = J x + f for the new state; the condensed form starts CG from
    the previous iterate x without extra code."""
    m = fx.MeshTri().refined(5)
    basis = fx.Basis(m, fx.ElementTriP1())

    @fx.NonlinearForm(hessian=True)
    def energy(u, _):
        return np.sqrt(1.0 + dot(grad(u), grad(u)))

    D = basis.get_dofs()

    def newton(warm):
        x = np.sin(np.pi * m.p[0])
        total = []
        for _ in range(20):
            J, f = energy.assemble(basis, x=x)
            sv = fx.solver_iter_pcg(rtol=1e-10, x0=None if warm else np.zeros(basis.N))
            x_new = fx.solve(*fx.condense(J, J @ x + f, x=x, D=D), solver=sv)
            total.append(sv.last_info["iterations"])
            if np.linalg.norm(x_new - x) < 1e-8:
                return x_new, total
            x = x_new
        raise AssertionError("Newton did not converge")

    xw, warm = newton(True)
    xc, cold = newton(False)
    assert len(warm) == len(cold)
    assert sum(warm) < sum(cold) and warm[-1] < cold[-1]
    assert np.allclose(xw, xc, atol=1e-7)


def test_errors_and_non_convergence():
    from skfemx import _core
    # saddle point: zero pressure diagonal (Jacobi) and indefinite (plain CG)
    bs = fx.Basis(fx.MeshTri().refined(3), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
    st = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q)
    sys_ = fx.condense(st.assemble(bs), np.ones(bs.N), D=bs.get_dofs().all(["u^1^1", "u^2^1"]))
    with pytest.raises(ValueError, match="not symmetric positive definite.*solver=\"lu\""):
        fx.solve(*sys_, solver="cg")
    b = fx.Basis(fx.MeshTri().refined(4), fx.ElementTriP1())
    A, f = laplace.assemble(b), load.assemble(b)
    neg = fx.condense(-1.0 * A, f, D=b.get_dofs())
    with pytest.raises(ValueError, match="breakdown.*not symmetric positive definite"):
        fx.solve(*neg, solver=fx.solver_iter_pcg(M=None))
    Z = _core.SparseMatrix.from_triplets(2, 2, [0, 1, 1], [1, 0, 1], [1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="diagonal entry A\\[0,0\\]"):
        fx.solve(Z, np.ones(2), solver="cg")
    # not converged: warning, last iterate returned
    big = fx.Basis(fx.MeshTet().refined(4), fx.ElementTetP1())
    sys_ = system(big, laplace)
    sv = fx.solver_iter_pcg(maxiter=3)
    with pytest.warns(RuntimeWarning, match="did not converge in 3 iterations"):
        x = fx.solve(*sys_, solver=sv)
    assert sv.last_info["converged"] is False and sv.last_info["iterations"] == 3
    assert np.all(np.isfinite(x)) and np.any(x != 0)
    # zero right-hand side: x = 0 at once
    sv = fx.solver_iter_pcg()
    assert not np.any(fx.solve(sys_[0], np.zeros(sys_[0].shape[0]), solver=sv))
    assert sv.last_info["iterations"] == 0


def test_scikit_fem_callable_form():
    sp = pytest.importorskip("scipy.sparse")
    b = fx.Basis(fx.MeshTri().refined(5), fx.ElementTriP2())
    A, f = laplace.assemble(b), load.assemble(b)
    D = b.get_dofs()
    # the preconditioner of the system that is solved (the condensed one), as in scikit-fem
    AII = fx.condense(A, D=D)
    x = fx.solve(*fx.condense(A, f, D=D), solver=fx.solver_iter_pcg(M=fx.build_pc_diag(AII)))
    xd = fx.solve(*fx.condense(A, f, D=D))
    assert np.linalg.norm(x - xd) <= 1e-6 * np.linalg.norm(xd)
    # called directly on a scipy matrix, as scikit-fem calls its solvers
    AII, bI, _, _ = fx.condense(A, f, D=D)
    S = sp.csr_matrix(AII.to_scipy())
    sv = fx.solver_iter_pcg()
    y = sv(S, np.asarray(bI))
    assert sv.last_info["converged"]
    assert np.linalg.norm(S @ y - np.asarray(bI)) <= 2e-8 * np.linalg.norm(np.asarray(bI))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fx.solver_iter_pcg(verbose=False)(S, np.asarray(bI))
