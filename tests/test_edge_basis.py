"""EdgeBasis (integrals along edges of 3D meshes) and Basis.probes /
interpolator; scikit-fem as the oracle where installed."""

import importlib

import numpy as np
import pytest

import skfemx as X


def axis(x):
    return np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)


def diag(x):
    return np.isclose(x[0], x[1])


def test_integral_along_path():
    # scikit-fem's EdgeBasis docstring (0.3332 on scikit-fem's refined mesh,
    # whose inner octahedra are split differently)
    m = X.MeshTet().refined(3).with_paths({"axis": axis})
    u = X.Basis(m, X.ElementTetP1()).project(lambda x: x[2] ** 2)
    eb = X.EdgeBasis(m, X.ElementTetP1(), edges="axis")
    assert abs(float(X.Functional(lambda w: w["u"]).assemble(eb, u=u)) - 1 / 3) < 2e-4
    # exact for a quadratic on P2
    u2 = X.Basis(m, X.ElementTetP2()).project(lambda x: x[2] ** 2)
    eb2 = X.EdgeBasis(m, X.ElementTetP2(), edges="axis")
    assert np.isclose(float(X.Functional(lambda w: w["u"]).assemble(eb2, u=u2)), 1 / 3, rtol=1e-12)
    # length, tangents and parameters
    assert np.isclose(np.asarray(eb.dx).sum(), 1.0)
    t = np.asarray(eb.tangents)
    assert np.allclose(np.abs(t[2]), 1.0) and np.allclose(t[:2], 0.0)
    assert np.allclose(np.asarray(eb.mesh_parameters()), 1 / 8)
    x = np.asarray(eb.global_coordinates())
    assert np.allclose(x[:2], 0.0)


def test_docstring_vs_skfem():
    sk = pytest.importorskip("skfem")
    sm = sk.MeshTet().refined(3)
    m = X.MeshTet(sm.p, sm.t).with_paths({"axis": axis})
    u = X.Basis(m, X.ElementTetP1()).project(lambda x: x[2] ** 2)
    eb = X.EdgeBasis(m, X.ElementTetP1(), edges="axis")
    assert round(float(X.Functional(lambda w: w["u"]).assemble(eb, u=u)), 4) == 0.3332


def test_edges_default_to_all_paths_and_orientation():
    m = X.MeshHex().refined(2)
    m = m.with_paths({"up": m.edges_satisfying(axis, tangent=[0, 0, 1]),
                      "down": m.edges_satisfying(axis, tangent=[0, 0, -1])})
    up = X.EdgeBasis(m, X.ElementHex1(), edges="up")
    down = X.EdgeBasis(m, X.ElementHex1(), edges="down")
    assert np.allclose(np.asarray(up.tangents)[2], 1.0)
    assert np.allclose(np.asarray(down.tangents)[2], -1.0)
    # the points do not depend on the orientation
    assert np.array_equal(np.asarray(up.global_coordinates()), np.asarray(down.global_coordinates()))
    both = X.EdgeBasis(m, X.ElementHex1())
    assert both.nelems == len(m.edges_satisfying(axis))
    f = X.LinearForm(lambda v, w: w.t[2] * v)
    assert np.allclose(np.asarray(f.assemble(up)), -np.asarray(f.assemble(down)))


def test_edge_basis_errors():
    with pytest.raises(ValueError, match="three-dimensional"):
        X.EdgeBasis(X.MeshTri(), X.ElementTriP1())
    m = X.MeshTet().refined(1).with_paths({"a": axis})
    eb = X.EdgeBasis(m, X.ElementTetP1(), edges="a")
    with pytest.raises(ValueError, match="w.n"):
        float(X.Functional(lambda w: w.n[0]).assemble(eb))
    with pytest.raises(ValueError, match="trial and test bases"):
        X.BilinearForm(lambda u, v, w: u * v).assemble(eb, X.Basis(m, X.ElementTetP1())).evaluate()


def _skfem_mesh(sk, name):
    q = np.linspace(0, 1, 3)
    if name == "MeshTet2":
        return sk.MeshTet2.init_ball(1)
    return getattr(sk, name).init_tensor(q, q, q)


def _skfemx_mesh(sm, name):
    if name == "MeshTet2":
        return X.MeshTet2(np.asarray(sm.doflocs), np.asarray(sm.dofs.element_dofs))
    return getattr(X, name)(sm.p, sm.t)


@pytest.mark.parametrize("name,E", [("MeshTet", "ElementTetP2"), ("MeshHex", "ElementHex2"),
                                    ("MeshTet2", "ElementTetP2"), ("MeshTet", "ElementTetP1")])
@pytest.mark.parametrize("oriented", [False, True])
def test_vs_skfem(name, E, oriented):
    sk = pytest.importorskip("skfem")
    sm = _skfem_mesh(sk, name)
    m = _skfemx_mesh(sm, name)
    pred = (lambda x: np.isclose(x[1], 0.0)) if name == "MeshTet2" else diag
    t = [0.3, -1.0, 0.2] if oriented else None
    sm = sm.with_paths({"p": sm.edges_satisfying(pred, tangent=t)})
    m = m.with_paths({"p": m.edges_satisfying(pred, tangent=t)})
    sb, xb = sk.EdgeBasis(sm, getattr(sk, E)(), edges="p"), X.EdgeBasis(m, getattr(X, E)(), edges="p")
    assert sb.nelems == xb.nelems > 0

    # items matched through the midpoints of the edges
    def order(x):
        return np.lexsort(np.round(np.asarray(x).mean(axis=2), 10)[::-1])
    so, xo = order(np.asarray(sb.global_coordinates())), order(xb.global_coordinates())
    tol = dict(rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(xb.global_coordinates())[:, xo], np.asarray(sb.global_coordinates())[:, so], **tol)
    assert np.allclose(np.asarray(xb.dx)[xo], np.asarray(sb.dx)[so], **tol)
    assert np.allclose(np.asarray(xb.mesh_parameters())[xo], np.asarray(sb.mesh_parameters())[so], **tol)
    assert np.allclose(np.asarray(xb.tangents)[:, xo], np.asarray(sb.tangents)[:, so], **tol)
    assert np.allclose(np.asarray(xb.X), sb.X) and np.allclose(np.asarray(xb.W), sb.W)

    def forms(lib):
        H = importlib.import_module(lib.__name__ + ".helpers")
        a = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), w.t) * H.dot(H.grad(v), w.t) * w.h + u * v * w.x[2])
        f = lib.LinearForm(lambda v, w: H.dot(H.grad(v), w.t) + v * w.x[0])
        return a, f
    (sa, sf), (xa, xf) = forms(sk), forms(X)
    key = {tuple(np.round(c, 11)): i for i, c in enumerate(sk.Basis(sm, getattr(sk, E)()).doflocs.T)}
    p = np.array([key[tuple(np.round(c, 11))] for c in X.Basis(m, getattr(X, E)()).doflocs.T])
    A, B = sa.assemble(sb).toarray()[np.ix_(p, p)], xa.assemble(xb).toarray()
    assert np.allclose(B, A, rtol=0, atol=1e-12 * np.abs(A).max())
    assert np.allclose(np.asarray(xf.assemble(xb)), sf.assemble(sb)[p], rtol=0, atol=1e-12)
    # projection onto the DOFs of the edges
    xp = xb.project(lambda x: x[0] + x[2] ** 2)
    sp = sb.project(lambda x: x[0] + x[2] ** 2)
    assert np.allclose(xp, sp[p], atol=1e-10)


# -- probes ---------------------------------------------------------------------
PROBE_CASES = [("MeshTri", "ElementTriP2"), ("MeshQuad", "ElementQuad2"), ("MeshTet", "ElementTetP2"),
               ("MeshHex", "ElementHex2"), ("MeshLine", "ElementLineP2")]


@pytest.mark.parametrize("M,E", PROBE_CASES)
def test_probes(M, E):
    m = getattr(X, M)().refined(2)
    m = m.morphed(*[lambda p, d=d: p[d] + 0.05 * np.sin(2 * p[(d + 1) % m.dim()]) for d in range(m.dim())])
    b = X.Basis(m, getattr(X, E)())
    u = b.project(lambda x: 1.0 + x[0] - 0.5 * x[-1] ** 2)
    rng = np.random.default_rng(0)
    # points inside: images of random reference points of random elements
    pts = np.asarray(b.global_coordinates())[:, rng.integers(0, m.nelements, 30), 0]
    vals = b.probes(pts) @ u
    assert np.allclose(np.asarray(vals), np.asarray(b.interpolator(u)(pts)))
    # at quadrature points the values equal those interpolated there
    x = np.asarray(b.global_coordinates())
    v = np.asarray(b.interpolate(u))
    sel = (np.arange(20) * 7) % m.nelements
    assert np.allclose(np.asarray(b.interpolator(u)(x[:, sel, 1])), v[sel, 1], atol=1e-12)
    with pytest.raises(ValueError, match="outside"):
        b.probes(np.full((m.gdim(), 1), 5.0))


def test_probes_vector_and_quadratic():
    m = X.MeshTet2.init_ball(1)
    b = X.Basis(m, X.ElementVector(X.ElementTetP2()))
    # isoparametric P2 reproduces linear functions
    u = b.project(lambda x: np.array([x[0], 2 * x[1], x[0] - x[2]]))
    pts = np.array([[0.1, 0.2, -0.3], [0.0, 0.0, 0.0], [-0.2, 0.1, 0.5]]).T
    P = b.probes(pts)
    assert P.shape == (9, b.N)
    vals = np.asarray(P @ u).reshape(3, 3)
    assert np.allclose(vals, [pts[0], 2 * pts[1], pts[0] - pts[2]], atol=1e-10)
    assert np.allclose(b.interpolator(u)(pts), vals)


@pytest.mark.parametrize("M,E", PROBE_CASES[:4])
def test_probes_vs_skfem(M, E):
    sk = pytest.importorskip("skfem")
    sm = getattr(sk, M)().refined(2)
    m = getattr(X, M)(sm.p, sm.t)
    sb, xb = sk.Basis(sm, getattr(sk, E)()), X.Basis(m, getattr(X, E)())
    key = {tuple(np.round(c, 11)): i for i, c in enumerate(sb.doflocs.T)}
    p = np.array([key[tuple(np.round(c, 11))] for c in xb.doflocs.T])
    u = np.sin(sb.doflocs[0] * 3) + sb.doflocs[1]
    pts = np.random.default_rng(1).uniform(0.01, 0.99, (sm.p.shape[0], 25))
    assert np.allclose(np.asarray(xb.probes(pts) @ u[p]), sb.probes(pts) @ u, atol=1e-12)



@pytest.mark.parametrize("M,E", [("MeshTri", "ElementTriP1"), ("MeshTet", "ElementTetP1"), ("MeshHex", "ElementHex1")])
def test_probes_graded_mesh(M, E):
    # thin, stretched cells (their boxes are only widened for rounding) and
    # points clustered where the cells are small, on the boundary and at
    # the vertices
    g = np.linspace(0, 1, 12) ** 4
    m = getattr(X, M).init_tensor(*([g] * getattr(X, M)._dim))
    b = X.Basis(m, getattr(X, E)())
    f = lambda x: 1.0 + 2.0 * x[0] - x[-1]  # noqa: E731
    u = f(b.doflocs)
    rng = np.random.default_rng(3)
    pts = np.hstack([rng.uniform(0, 1, (m.dim(), 200)) ** 4, m.p[:, ::5]])
    assert np.allclose(np.asarray(b.probes(pts) @ u), f(pts), rtol=0, atol=1e-12)


def test_probes_cache_follows_the_coordinates():
    """The point locator is kept on the mesh: copies with other coordinates
    (scaled, translated, morphed, the linear mesh of a curved one) locate in
    their own geometry, also after the original was probed."""
    m = X.MeshTri().refined(3)
    b = X.Basis(m, X.ElementTriP1())
    u = b.doflocs[0] + 2 * b.doflocs[1]
    pts = np.array([[0.3, 0.7, 0.05], [0.6, 0.2, 0.95]])
    assert np.allclose(np.asarray(b.probes(pts) @ u), pts[0] + 2 * pts[1])
    # (copy, map of the points, a point of the original domain outside the copy)
    cases = [(m.scaled(0.5), lambda x: 0.5 * x, [0.75, 0.75]),
             (m.translated([1.0, -1.0]), lambda x: x + np.array([[1.0], [-1.0]]), [0.5, 0.5]),
             # affine, so that the points keep their barycentric coordinates
             (m.morphed(lambda p: p[0] + 0.5 * p[1]), lambda x: np.array([x[0] + 0.5 * x[1], x[1]]), [0.1, 0.9])]
    for t, f, out in cases:
        bt = X.Basis(t, X.ElementTriP1())
        # the same DOF vector: its value at the image of a point is unchanged
        assert np.allclose(np.asarray(bt.probes(f(pts)) @ u), pts[0] + 2 * pts[1])
        if out is not None:
            b.probes(np.array(out)[:, None])
            with pytest.raises(ValueError, match="outside"):
                bt.probes(np.array(out)[:, None])
    # tag-only copies share the locator
    mt = m.with_boundaries({"left": lambda x: x[0] == 0})
    assert np.allclose(np.asarray(X.Basis(mt, X.ElementTriP1()).probes(pts) @ u), pts[0] + 2 * pts[1])
    # a curved disk and its linear mesh, an octagon: a point between the
    # boundary vertices, inside the disk and outside the octagon
    c = X.MeshTri2.init_circle(1)
    a = np.pi / 8
    x = 0.99 * np.array([[np.cos(a)], [np.sin(a)]])
    X.Basis(c, X.ElementTriP2()).probes(x)
    with pytest.raises(ValueError, match="outside"):
        X.Basis(c.to_linear(), X.ElementTriP1()).probes(x)
    X.Basis(c, X.ElementTriP2()).probes(x)
