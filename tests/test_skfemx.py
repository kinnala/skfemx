import numpy as np
import pytest

import skfemx
from skfemx import (
    Basis, BilinearForm, ElementComposite, ElementHex1, ElementHex2, ElementQuad1, ElementQuad2,
    ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2, ElementVector, FacetBasis, Functional,
    LinearForm, MeshHex, MeshQuad, MeshTet, MeshTri, bmat, concatenate, condense, solve,
)
from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace, eye, inv, det, mul, transpose

CASES = [
    (MeshTri, ElementTriP1, 1, (2, 5)),
    (MeshTri, ElementTriP2, 2, (2, 5)),
    (MeshQuad, ElementQuad1, 1, (2, 5)),
    (MeshQuad, ElementQuad2, 2, (2, 5)),
    (MeshTet, ElementTetP1, 1, (2, 4)),
    (MeshTet, ElementTetP2, 2, (2, 4)),
    (MeshHex, ElementHex1, 1, (1, 3)),
    (MeshHex, ElementHex2, 2, (1, 3)),
]


def exact(x):
    out = 1.0
    for d in range(x.shape[0]):
        out = out * np.sin(np.pi * x[d])
    return out


@BilinearForm
def laplace(u, v, w):
    return dot(grad(u), grad(v))


@LinearForm
def load(v, w):
    dim = w.x.shape[0]
    return dim * np.pi ** 2 * exact(w.x) * v


@Functional
def l2err(w):
    return (w["uh"] - exact(w.x)) ** 2


@pytest.mark.parametrize("M, E, p, levels", CASES)
def test_convergence(M, E, p, levels):
    errs, hs = [], []
    for n in range(*levels):
        m = M().refined(n)
        basis = Basis(m, E())
        x = solve(*condense(laplace.assemble(basis), load.assemble(basis), D=basis.get_dofs()))
        errs.append(np.sqrt(float(l2err.assemble(basis, uh=x))))
        hs.append(0.5 ** n)
    rate = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    assert rate > p + 1 - 0.25, (rate, errs)


@pytest.mark.parametrize("M, E", [(c[0], c[1]) for c in CASES])
def test_divergence_theorem_on_facets(M, E):
    m = M.init_tensor(*([np.linspace(0, 1, 3)] * M._dim))
    fb = FacetBasis(m, E())
    b = Basis(m, E())
    area = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(fb)
    flux = Functional(lambda w: dot(w.x, w.n)).assemble(fb)
    vol = Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(b)
    dim = M._dim
    assert float(area) == pytest.approx(2 * dim)
    assert float(flux) == pytest.approx(dim * float(vol))


@pytest.mark.parametrize("M, E", [(MeshTri, ElementTriP1), (MeshQuad, ElementQuad2), (MeshTet, ElementTetP2), (MeshHex, ElementHex1)])
def test_elasticity_patch(M, E):
    """A linear displacement field is reproduced exactly."""
    m = M().refined(1)
    basis = Basis(m, ElementVector(E()))
    lam, mu = 2.0, 1.5

    @BilinearForm
    def a(u, v, w):
        eps_u, eps_v = sym_grad(u), sym_grad(v)
        return 2 * mu * ddot(eps_u, eps_v) + lam * trace(eps_u) * trace(eps_v)

    dim = M._dim
    G = np.arange(1, dim * dim + 1).reshape(dim, dim) / 10.0
    X = basis.doflocs
    names = basis.dofnames()
    comp = np.zeros(basis.N, dtype=int)
    ed = basis.element_dofs
    for j, nm in enumerate(names):
        comp[ed[j]] = int(nm.split("^")[1]) - 1
    uex = np.einsum("ij,jn->in", G, X)[comp, np.arange(basis.N)]
    D = basis.get_dofs()
    x = uex.copy()
    x[~np.isin(np.arange(basis.N), np.asarray(D))] = 0.0
    sol = solve(*condense(a.assemble(basis), np.zeros(basis.N), x=x, D=D))
    assert np.allclose(sol, uex, atol=1e-10)


def stokes_composite(m):
    e = ElementVector(ElementTriP2()) * ElementTriP1()
    b = Basis(m, e, intorder=4)

    @BilinearForm
    def a(u, p, v, q, w):
        return ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q

    @LinearForm
    def f(v, q, w):
        return w.x[1] * v[0] - v[1]

    x = solve(*condense(a.assemble(b), f.assemble(b), D=b.get_dofs().all(["u^1^1", "u^2^1"])))
    (u, bu), (p, bp) = b.split(x)
    return u, p, bu, bp


def stokes_blocks(m):
    bu = Basis(m, ElementVector(ElementTriP2()), intorder=4)
    bp = Basis(m, ElementTriP1(), intorder=4)
    A = BilinearForm(lambda u, v, w: ddot(grad(u), grad(v))).assemble(bu)
    B = -BilinearForm(lambda u, q, w: div(u) * q).assemble(bu, bp)
    C = BilinearForm(lambda p, q, w: p * q).assemble(bp)
    K = bmat([[A, B.T], [B, -1e-8 * C]])
    F = concatenate([LinearForm(lambda v, w: w.x[1] * v[0] - v[1]).assemble(bu), np.zeros(bp.N)])
    x = solve(*condense(K, F, D=bu.get_dofs()))
    return x[: bu.N], x[bu.N:]


def test_stokes_composite_equals_blocks():
    m = MeshTri().refined(3)
    u1, p1, bu, bp = stokes_composite(m)
    u2, p2 = stokes_blocks(m)
    assert bu.N == len(u2) and bp.N == len(p2)
    assert np.allclose(u1, u2, atol=1e-10)
    assert np.allclose(p1 - p1.mean(), p2 - p2.mean(), atol=1e-6)


def test_composite_on_hex():
    m = MeshHex().refined(1)
    e = ElementComposite(ElementVector(ElementHex2()), ElementHex1())
    b = Basis(m, e)

    @BilinearForm
    def a(u, p, v, q, w):
        return ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-6 * p * q

    @LinearForm
    def f(v, q, w):
        return -v[2]

    x = solve(*condense(a.assemble(b), f.assemble(b), D=b.get_dofs().all(["u^1^1", "u^2^1", "u^3^1"])))
    (u, _), (p, _) = b.split(x)
    assert np.isfinite(u).all() and np.abs(u).max() < 1e-2


def test_everything_is_lazy():
    m = MeshTri().refined(4)
    basis = Basis(m, ElementTriP2())
    A = laplace.assemble(basis)
    b = load.assemble(basis)
    system = condense(A + 0.0 * A, 2 * b - b, D=basis.get_dofs())
    assert not m.is_materialized
    assert not basis.is_materialized
    assert not A.is_evaluated and not b.is_evaluated
    x = solve(*system)
    assert m.is_materialized and A.is_evaluated and b.is_evaluated
    assert len(x) == basis.N


def test_symbolic_derivatives_and_helpers():
    """Nonlinear helpers compile and integrate correctly."""
    m = MeshQuad().refined(3)
    b = Basis(m, ElementQuad2(), intorder=10)
    one = Functional(lambda w: det(eye(1.0 + w.x[0], 2)) * 0 + 1.0)
    assert float(one.assemble(b)) == pytest.approx(1.0)
    f = Functional(lambda w: np.exp(w.x[0]) * np.cos(w.x[1]) + det(inv(eye(2.0, 2))))
    assert float(f.assemble(b)) == pytest.approx((np.e - 1) * np.sin(1.0) + 0.25, rel=1e-10)
    g = Functional(lambda w: ddot(mul(transpose(eye(w.x[0], 2)), eye(w.x[1], 2)), eye(1.0, 2)))
    assert float(g.assemble(b)) == pytest.approx(2 * 0.25, rel=1e-12)


def test_newton_with_fields():
    m = MeshTri().refined(4)
    b = Basis(m, ElementTriP2())
    x = np.zeros(b.N)

    @BilinearForm
    def J(du, v, w):
        u = w["u"]
        return (1 + u ** 2) * dot(grad(du), grad(v)) + 2 * u * du * dot(grad(u), grad(v))

    @LinearForm
    def F(v, w):
        u = w["u"]
        return (1 + u ** 2) * dot(grad(u), grad(v)) - 10.0 * v

    D = b.get_dofs()
    for _ in range(10):
        dx = solve(*condense(J.assemble(b, u=x), -F.assemble(b, u=x), D=D))
        x = x + dx
        if np.linalg.norm(dx) < 1e-12:
            break
    assert np.linalg.norm(dx) < 1e-10
    res = np.asarray(F.assemble(b, u=x))
    I = np.setdiff1d(np.arange(b.N), np.asarray(D))
    assert np.abs(res[I]).max() < 1e-10


def test_named_boundaries_and_cholesky():
    m = MeshQuad().refined(4).with_boundaries({"left": lambda x: x[0] == 0, "right": lambda x: x[0] == 1})
    b = Basis(m, ElementQuad1())
    x = np.zeros(b.N)
    x[np.asarray(b.get_dofs("right"))] = 1.0
    sol = solve(*condense(laplace.assemble(b), np.zeros(b.N), x=x, D=b.get_dofs({"left", "right"})), solver="cholesky")
    assert np.allclose(sol, b.doflocs[0], atol=1e-12)


def test_errors():
    b = Basis(MeshTri(), ElementTriP1())
    with pytest.raises(ValueError, match="not bilinear"):
        BilinearForm(lambda u, v, w: u * u * v).assemble(b).evaluate()
    with pytest.raises(ValueError, match="scalar"):
        BilinearForm(lambda u, v, w: grad(u) * grad(v)).assemble(b).evaluate()
    with pytest.raises(ValueError, match="FacetBasis"):
        LinearForm(lambda v, w: w.n[0] * v).assemble(b).evaluate()
    with pytest.raises(ValueError):
        Basis(MeshTri(), ElementQuad1())


def test_condense_x_without_load():
    # scikit-fem: condense(A, x=x, D=D) has a zero right-hand side
    import skfemx as X
    m = X.MeshTri().refined(3)
    basis = X.Basis(m, X.ElementTriP1())
    A = X.BilinearForm(lambda u, v, w: X.helpers.dot(X.helpers.grad(u), X.helpers.grad(v))).assemble(basis)
    x = basis.zeros()
    left = basis.get_dofs(lambda p: p[0] == 0.0)
    x[left] = 1.0
    u = X.solve(*X.condense(A, x=x, D=basis.get_dofs()))
    assert np.allclose(u[left], 1.0)
    assert np.all(u >= -1e-12) and np.all(u <= 1 + 1e-12)


def test_no_legacy_names():
    import importlib
    assert not hasattr(skfemx, "InteriorBasis") and not hasattr(skfemx, "BoundaryFacetBasis")
    with pytest.raises(ImportError):
        importlib.import_module("skfemx.autodiff")
    assert skfemx.NonlinearForm is skfemx.forms.NonlinearForm


def test_helpers_at_top_level():
    import skfemx
    from skfemx import helpers
    ns = {}
    exec("from skfemx import *", ns)
    for name in helpers.__all__:
        if name == "d":            # one-letter alias: only in skfemx.helpers
            assert "d" not in ns
            continue
        assert getattr(skfemx, name) is getattr(helpers, name)
        assert ns[name] is getattr(helpers, name)
    m = ns["MeshTri"]().refined(2)
    b = ns["Basis"](m, ns["ElementTriP1"]())
    dot, grad = ns["dot"], ns["grad"]
    A = ns["BilinearForm"](lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    assert abs(A.toarray().sum()) < 1e-12
