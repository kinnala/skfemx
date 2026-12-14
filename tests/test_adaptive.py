"""Adaptive refinement of line, triangle and tetrahedral meshes:
scikit-fem's algorithms and numbering, tags carried over, adaptive_theta
and the estimator loop of scikit-fem's ex22."""

import importlib
import warnings

import numpy as np
import pytest

import skfemx as X


def _domain_measure(m):
    E = {"line": X.ElementLineP0, "tri": X.ElementTriP0, "tet": X.ElementTetP0}[m._kind]
    return float(np.asarray(X.Basis(m, E(), intorder=4).dx).sum())


@pytest.mark.parametrize("m", [X.MeshLine(np.linspace(0, 1, 6) ** 2), X.MeshTri.init_lshaped().refined(1),
                               X.MeshTet().refined(1)])
def test_conforming_and_marked_elements_split(m):
    rng = np.random.default_rng(0)
    measure = _domain_measure(m)
    for _ in range(3):
        marked = rng.choice(m.nelements, size=max(1, m.nelements // 4), replace=False)
        r = m.refined(marked)
        assert not r.is_materialized
        # conforming: no hanging nodes, every facet has one or two elements
        # and the boundary is the same
        assert np.isclose(_domain_measure(r), measure, rtol=1e-12)
        nb = len(r.boundary_facets())
        assert nb == len(m.boundary_facets()) or m.dim() > 1
        # every marked element was split: no element of r is a marked element
        old = {tuple(sorted(c)) for c in m.t[:, marked].T}
        assert not old & {tuple(sorted(c)) for c in r.t.T}
        assert r.nelements > m.nelements
        m = r
    # a boolean mask is the same as the indices
    mask = np.zeros(m.nelements, bool)
    mask[::3] = True
    assert np.array_equal(m.refined(mask).t, m.refined(np.nonzero(mask)[0]).t)


def test_errors():
    with pytest.raises(NotImplementedError, match="adaptive"):
        X.MeshQuad().refined([0])
    with pytest.raises(NotImplementedError, match="adaptive"):
        X.MeshHex().refined(np.array([0]))
    with pytest.raises(ValueError, match="out of range"):
        X.MeshTri().refined([7]).p
    with pytest.raises(TypeError):
        X.MeshTri().refined(np.array([0.5]))


def test_tags_carried_over():
    m = X.MeshTri.init_tensor(np.linspace(0, 1, 4), np.linspace(0, 1, 4)).with_defaults()
    m = m.with_subdomains({"lower": lambda x: x[1] < 0.5})
    r = m.refined(m.elements_satisfying(lambda x: x[0] < 0.4)).refined([0, 3, 7])
    for k in ("left", "right", "bottom", "top"):
        x = r.p[:, r.facets[:, r.boundaries[k]]].mean(axis=1)
        ref = r.facets_satisfying({"left": lambda x: np.isclose(x[0], 0), "right": lambda x: np.isclose(x[0], 1),
                                   "bottom": lambda x: np.isclose(x[1], 0),
                                   "top": lambda x: np.isclose(x[1], 1)}[k], boundaries_only=True)
        assert np.array_equal(r.boundaries[k], ref), k
        assert len(x[0]) > 0
    assert np.array_equal(r.subdomains["lower"], r.elements_satisfying(lambda x: x[1] < 0.5))
    # lines keep their subdomains (scikit-fem drops them)
    ml = X.MeshLine(np.linspace(0, 1, 7)).with_subdomains({"s": lambda x: x[0] < 0.5})
    rl = ml.refined([1, 4]).refined([0, 2])
    assert np.array_equal(rl.subdomains["s"], rl.elements_satisfying(lambda x: x[0] < 0.5))


@pytest.mark.parametrize("cls", [X.MeshTri2, X.MeshTet2])
def test_quadratic_meshes(cls):
    m = cls.init_circle(1) if cls is X.MeshTri2 else cls.init_ball(1)
    marked = np.arange(0, m.nelements, 3)
    straight, curved = m.refined(marked), m.refined(marked, curved=True)
    assert type(straight) is cls and type(curved) is cls
    assert np.array_equal(straight.t, curved.t)
    # the quadratic map restricted to a child is quadratic: the curved mesh
    # has the same domain; the straight one loses the curvature
    assert np.isclose(_domain_measure(curved), _domain_measure(m), rtol=1e-12)
    assert _domain_measure(straight) < _domain_measure(m) - 1e-3


def test_adaptive_theta():
    est = np.array([0.1, 0.9, 0.5, 0.46, 1.0])
    # strictly above theta * max, as in scikit-fem
    assert np.array_equal(X.adaptive_theta(est), [1, 4])
    assert np.array_equal(X.adaptive_theta(est, theta=0.95), [4])
    assert np.array_equal(X.adaptive_theta(est, max=0.2), [1, 2, 3, 4])
    from skfemx.utils import adaptive_theta
    assert adaptive_theta is X.adaptive_theta


# -- scikit-fem as the oracle ---------------------------------------------------
def _skfem_cases(sk):
    x = np.linspace(0, 1, 4)
    return [sk.MeshLine(np.linspace(0, 1, 9) ** 2), sk.MeshTri.init_lshaped().refined(1),
            sk.MeshTri.init_tensor(x, x ** 2), sk.MeshTri.init_circle(2), sk.MeshTet.init_tensor(x, x, x),
            sk.MeshTet().refined(1), sk.MeshTet.init_ball(1)]


@pytest.mark.parametrize("case", range(7))
def test_same_meshes_as_skfem(case):
    sk = pytest.importorskip("skfem")
    sm = _skfem_cases(sk)[case]
    m = getattr(X, type(sm).__name__)(sm.p, sm.t)
    rng = np.random.default_rng(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(4):
            marked = np.sort(rng.choice(sm.nelements, size=max(1, sm.nelements // 5), replace=False))
            sm, m = sm.refined(marked), m.refined(marked)
            assert np.array_equal(m.p, sm.p)
            assert np.array_equal(m.t, sm.t)


def _facets(m, ix, ori=None):
    f = np.sort(np.asarray(m.facets)[:, np.asarray(ix)], axis=0)
    if ori is None:
        return {tuple(c) for c in f.T}
    inside = np.asarray(m.f2t)[np.asarray(ori), np.asarray(ix)]
    return {tuple(c) + (e,) for c, e in zip(f.T, inside)}


@pytest.mark.parametrize("name", ["MeshTri", "MeshTet"])
def test_tags_vs_skfem(name):
    sk = pytest.importorskip("skfem")
    from skfem.generic_utils import OrientedBoundary
    x = np.linspace(0, 1, 4)
    sm = getattr(sk, name).init_tensor(*([x] * (2 if name == "MeshTri" else 3)))
    mid = sm.facets_satisfying(lambda y: np.isclose(y[0], 1 / 3))
    sm = sm.with_boundaries({"left": lambda y: np.isclose(y[0], 0),
                             "mid": OrientedBoundary(mid, (np.arange(len(mid)) % 2).astype(int))},
                            boundaries_only=False)
    sm = sm.with_subdomains({"s": lambda y: y[0] < 0.5})
    if name == "MeshTet":
        sm = sm.with_paths({"p": sm.edges_satisfying(lambda y: np.isclose(y[1], 0) & np.isclose(y[2], 0),
                                                     tangent=[-1, 0, 0])})
    m = X.Mesh.from_skfem(sm)
    rng = np.random.default_rng(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(3):
            marked = np.sort(rng.choice(sm.nelements, size=sm.nelements // 4, replace=False))
            sm, m = sm.refined(marked), m.refined(marked)
    assert np.array_equal(m.t, sm.t)
    assert _facets(m, m.boundaries["left"]) == _facets(sm, sm.boundaries["left"])
    assert (_facets(m, m.boundaries["mid"], m.boundary_orientations["mid"])
            == _facets(sm, sm.boundaries["mid"], sm.boundaries["mid"].ori))
    assert np.array_equal(m.subdomains["s"], np.sort(sm.subdomains["s"]))
    if name == "MeshTet":
        def pairs(mm, ix):
            e = np.asarray(mm.edges)[:, np.asarray(ix)]
            return {tuple(c) for c in np.where(np.asarray(ix.ori) == 1, e[::-1], e).T}
        assert pairs(m, m.paths["p"]) == pairs(sm, sm.paths["p"])


@pytest.mark.parametrize("name", ["MeshTri2", "MeshTet2"])
def test_quadratic_vs_skfem(name):
    sk = pytest.importorskip("skfem")
    sm = sk.MeshTri2.init_circle(1) if name == "MeshTri2" else sk.MeshTet2.init_ball(1)
    m = getattr(X, name)(np.asarray(sm.doflocs), np.asarray(sm.dofs.element_dofs))
    marked = np.arange(0, sm.nelements, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sm.refined(marked)
    b = m.refined(marked)
    assert np.array_equal(b.t, a.t)
    assert np.array_equal(b.p, a.p[:, :b.p.shape[1]])

    def key(d):
        return {tuple(np.round(c, 12)) for c in np.asarray(d).T}
    assert key(b.doflocs) == key(a.doflocs)


def _ex22(lib, nloop=6):
    """scikit-fem's ex22: adaptive Poisson on the L-shaped domain."""
    H = importlib.import_module(lib.__name__ + ".helpers")
    m = lib.MeshTri.init_lshaped().refined(2)
    e = lib.ElementTriP1()

    def load_func(x, y):
        return 1.

    laplace = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)))
    load = lib.LinearForm(lambda v, w: load_func(*w.x) * v)

    def eval_estimator(m, u):
        basis = lib.Basis(m, e)
        eta_k = lib.Functional(lambda w: w.h ** 2 * load_func(*w.x) ** 2).elemental(basis, w=basis.interpolate(u))
        fbasis = [lib.InteriorFacetBasis(m, e, side=i) for i in [0, 1]]
        w = {"u" + str(i + 1): fbasis[i].interpolate(u) for i in [0, 1]}
        eta_e = lib.Functional(lambda w: w.h * H.dot(H.grad(w["u1"]) - H.grad(w["u2"]), w.n) ** 2).elemental(
            fbasis[0], **w)
        tmp = np.zeros(m.facets.shape[1])
        np.add.at(tmp, fbasis[0].find, eta_e)
        return eta_k + np.sum(0.5 * tmp[m.t2f], axis=0)

    for itr in reversed(range(nloop)):
        basis = lib.Basis(m, e)
        K, f = laplace.assemble(basis), load.assemble(basis)
        u = np.asarray(lib.solve(*lib.condense(K, f, D=basis.get_dofs())))
        if itr > 0:
            m = m.refined(lib.adaptive_theta(eval_estimator(m, u))).smoothed()
    return m, u


def test_ex22_vs_skfem():
    """The estimator loop of ex22 ends with the same mesh and solution as
    scikit-fem's. The meshes are numbered differently (skfemx numbers the
    vertices of the first, uniform, refinement differently), so vertices and
    elements are compared as sets."""
    sk = pytest.importorskip("skfem")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, ua = _ex22(sk)
    b, ub = _ex22(X)
    assert (a.nvertices, a.nelements) == (b.nvertices, b.nelements) and a.nelements > 500
    ka = {tuple(np.round(c, 9)): i for i, c in enumerate(a.p.T)}
    perm = np.array([ka[tuple(np.round(c, 9))] for c in b.p.T])
    assert np.allclose(a.p[:, perm], b.p, rtol=0, atol=1e-14)
    assert {tuple(sorted(c)) for c in a.t.T} == {tuple(sorted(perm[c])) for c in b.t.T}
    assert np.allclose(ua[perm], ub, rtol=0, atol=1e-13)
