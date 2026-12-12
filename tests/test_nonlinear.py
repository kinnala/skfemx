"""NonlinearForm: symbolic linearisation, cache=True, and scikit-fem master parity."""
import importlib

import numpy as np
import pytest

import skfemx
from skfemx import _core

try:
    import skfem
    import skfem.autodiff  # noqa: F401  (scikit-fem master)
except ImportError:
    skfem = None


def _autodiff(lib):
    """(helpers, NonlinearForm): skfem.autodiff in scikit-fem master; in
    skfemx NonlinearForm is in the top-level namespace and works with the
    ordinary skfemx.helpers."""
    if lib.__name__ == "skfem":
        return importlib.import_module("skfem.autodiff.helpers"), importlib.import_module("skfem.autodiff").NonlinearForm
    return lib.helpers, lib.NonlinearForm


def newton_ex54(lib, cache=False):
    """docs/examples/ex54.py (serial)."""
    H, NF = _autodiff(lib)
    m = lib.MeshHex.init_tensor(np.linspace(0, 5, 20), np.linspace(0, 1, 6), np.linspace(0, 1, 6))
    m = m.refined().with_defaults()
    basis = lib.Basis(m, lib.ElementHex1())

    @NF
    def nonlinf(u, v, _):
        return H.dot((u + 1) * H.grad(u), H.grad(v)) - 1.0 * v

    l2 = lib.Functional(lambda w: w["u"] ** 2)
    x = basis.zeros()
    kw = {"cache": True} if cache else {}
    for itr in range(100):
        J, f = nonlinf.assemble(basis, x=x, **kw)
        dx = lib.solve(*lib.condense(J, f, D=basis.get_dofs({"left", "right"})))
        if np.sqrt(float(l2.assemble(basis, u=dx))) < 1e-6:
            break
        x += 0.95 * dx
    return x, itr, basis.doflocs


def minimal_surface(lib):
    """docs/examples/ex45.py: energy form, hessian=True."""
    H, NF = _autodiff(lib)
    m = lib.MeshTri().refined(5)

    @NF(hessian=True)
    def energy(u, _):
        return np.sqrt(1.0 + H.dot(H.grad(u), H.grad(u)))

    basis = lib.Basis(m, lib.ElementTriP1())
    D = m.boundary_nodes()
    x = np.sin(np.pi * m.p[0])
    for itr in range(100):
        x_prev = x.copy()
        x += lib.solve(*lib.condense(*energy.assemble(basis, x=x), D=D))
        if np.linalg.norm(x - x_prev) < 1e-8:
            break
    return x, itr, basis.doflocs


def hyperelastic(lib, cache=False):
    """St. Venant-Kirchhoff energy from docs/examples/ex51.py, vector Q1."""
    H, NF = _autodiff(lib)
    m = lib.MeshQuad.init_tensor(np.linspace(0, 5, 31), np.linspace(0, 0.5, 6)).with_defaults()
    basis = lib.Basis(m, lib.ElementVector(lib.ElementQuad1()))

    @NF(hessian=True)
    def J(u, w):
        G = H.grad(u)
        eps = 0.5 * (G + H.transpose(G) + H.mul(H.transpose(G), G))
        sig = 2 * eps + H.eye(H.trace(eps), 2)
        return 0.5 * H.ddot(sig, eps) - 1e-2 * u[1] - 5e-2 * u[0]

    x = np.zeros(basis.N)
    D = basis.get_dofs({"left"})
    kw = {"cache": True} if cache else {}
    for itr in range(40):
        dx = lib.solve(*lib.condense(*J.assemble(basis, x=x, **kw), D=D))
        x += dx
        if np.linalg.norm(dx) < 1e-10:
            break
    return x, itr, None


needs_master = pytest.mark.skipif(skfem is None, reason="needs scikit-fem master (skfem.autodiff)")


@needs_master
@pytest.mark.parametrize("problem", [newton_ex54, minimal_surface, hyperelastic])
def test_matches_scikit_fem_master(problem):
    xs, its_s, ls = problem(skfem)
    xr, its_r, lr = problem(skfemx)
    assert its_s == its_r
    if ls is not None:
        # refined() numbers new vertices differently: match dofs by location
        from scipy.spatial import cKDTree
        dist, ix = cKDTree(ls.T).query(lr.T)
        assert dist.max() < 1e-12
        xs = xs[ix]
    assert np.allclose(xr, xs, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("problem", [newton_ex54, hyperelastic])
def test_cache_reuses_symbolic_factorization(problem):
    _core.clear_symbolic_cache()
    x0, n0, _ = problem(skfemx, cache=False)
    built0, reused0, num0 = _core.solver_stats()
    # without cache=True the pattern may change between iterations (dropped
    # zeros); identical patterns still reuse the analysis
    assert built0 + reused0 == num0 and built0 >= 1
    _core.clear_symbolic_cache()
    x1, n1, _ = problem(skfemx, cache=True)
    built1, reused1, num1 = _core.solver_stats()
    assert n0 == n1 and np.allclose(x0, x1, rtol=1e-12, atol=1e-14)
    assert built1 == 1 and reused1 == num1 - 1 > 0


def test_cache_with_bilinear_and_sums():
    from skfemx import Basis, BilinearForm, ElementTriP2, LinearForm, MeshTri, condense, solve
    from skfemx.helpers import dot, grad
    b = Basis(MeshTri().refined(3), ElementTriP2())
    a = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
    m = BilinearForm(lambda u, v, w: w["k"] * u * v)
    f = LinearForm(lambda v, w: 1.0 * v)
    _core.clear_symbolic_cache()
    xs = []
    for k in (0.0, 1.0, 2.0):          # k = 0 makes the mass part numerically zero
        A = a.assemble(b, cache=True) + m.assemble(b, k=k, cache=True)
        assert A.evaluate().reuses_symbolic
        xs.append(solve(*condense(A, f.assemble(b), D=b.get_dofs())))
    assert _core.solver_stats()[:2] == (1, 2)
    ref = solve(*condense(a.assemble(b) + m.assemble(b, k=2.0), f.assemble(b), D=b.get_dofs()))
    assert np.allclose(xs[-1], ref)


def test_composite_residual_form():
    """Navier-Stokes-like residual with ElementComposite, checked against a
    finite-difference Jacobian."""
    from skfemx import Basis, ElementTriP1, ElementTriP2, ElementVector, MeshTri
    from skfemx import NonlinearForm
    from skfemx.helpers import ddot, div, dot, grad, mul

    b = Basis(MeshTri().refined(2), ElementVector(ElementTriP2()) * ElementTriP1(), intorder=6)

    @NonlinearForm
    def ns(u, p, v, q, w):
        return ddot(grad(u), grad(v)) + dot(mul(grad(u), u), v) - div(v) * p - div(u) * q + 0.1 * p ** 3 * q

    rng = np.random.default_rng(1)
    x = rng.standard_normal(b.N) * 0.1
    J, f = ns.assemble(b, x=x)
    J = J.toarray()
    dx = rng.standard_normal(b.N) * 1e-6
    f2 = np.asarray(ns.assemble(b, x=x + dx)[1])
    # -F(x + dx) + F(x) = -J dx + O(|dx|^2)
    assert np.allclose(np.asarray(f) - f2, J @ dx, rtol=1e-4, atol=1e-10)


def test_lazy_and_copies_x():
    from skfemx import Basis, ElementTriP1, MeshTri
    from skfemx import NonlinearForm
    from skfemx.helpers import dot, grad
    b = Basis(MeshTri().refined(2), ElementTriP1())
    nf = NonlinearForm(lambda u, v, w: (1 + u ** 2) * dot(grad(u), grad(v)) - v)
    x = np.ones(b.N)
    J, f = nf.assemble(b, x=x)
    assert not J.is_evaluated and not f.is_evaluated
    f_ref = np.asarray(nf.assemble(b, x=np.ones(b.N))[1])
    x += 1.0                            # must not affect the lazy pair
    assert np.allclose(np.asarray(f), f_ref)


def test_errors():
    from skfemx import Basis, ElementTriP1, MeshTri
    from skfemx import NonlinearForm
    b = Basis(MeshTri(), ElementTriP1())
    with pytest.raises(ValueError, match="linear in the test"):
        np.asarray(NonlinearForm(lambda u, v, w: u * v * v).assemble(b)[1])
    with pytest.raises(ValueError, match="test function"):
        np.asarray(NonlinearForm(lambda u, v, w: u ** 2 + v).assemble(b)[1])
