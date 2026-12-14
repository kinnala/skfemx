"""Interior facets: InteriorFacetBasis, both sides at the same points,
cross-side assembly, b0 @ b1, asm with lists of bases and jump;
scikit-fem as the oracle where installed."""

import importlib

import numpy as np
import pytest

import skfemx as X
from skfemx.helpers import dot, grad, jump

MESHES = [
    ("MeshTri", "ElementTriP2", 2), ("MeshQuad", "ElementQuad2", 2), ("MeshTet", "ElementTetP2", 1),
    ("MeshHex", "ElementHex1", 1),
]


def _curved():
    q = np.linspace(0, 1, 3)
    return [
        X.MeshTri2.init_circle(1), X.MeshTet2.init_ball(1),
        X.MeshQuad2.init_tensor(q, q).morphed(lambda p: p[0] + 0.1 * np.sin(3 * p[1])),
        X.MeshHex2.init_tensor(q, q, q).morphed(lambda p: p[0] + 0.1 * np.sin(3 * p[1])),
    ]


@pytest.mark.parametrize("m", [X.MeshTri().refined(2), X.MeshQuad().refined(2), X.MeshTet().refined(1),
                               X.MeshHex().refined(1), X.MeshLine(np.linspace(0, 1, 6))] + _curved())
def test_sides_share_points_and_normals(m):
    b0 = X.InteriorFacetBasis(m, m.elem(), side=0)
    b1 = X.InteriorFacetBasis(m, m.elem(), side=1)
    assert np.array_equal(b0.find, np.nonzero(m.f2t[1] >= 0)[0])
    assert np.array_equal(b0.find, b1.find)
    tol = dict(rtol=0, atol=1e-13)
    assert np.allclose(np.asarray(b0.global_coordinates()), np.asarray(b1.global_coordinates()), **tol)
    assert np.allclose(np.asarray(b0.normals), np.asarray(b1.normals), **tol)
    assert np.allclose(np.asarray(b0.dx), np.asarray(b1.dx), **tol)
    assert np.allclose(np.asarray(b0.mesh_parameters()), np.asarray(b1.mesh_parameters()), **tol)
    # the normal points out of f2t[0]
    x = np.asarray(b0.global_coordinates())
    c = m.p[:, m.t[:, m.f2t[0, b0.find]]].mean(axis=1)
    assert np.all(np.einsum("ijk,ijk->jk", np.asarray(b0.normals), x - c[:, :, None]) > 0)
    # a continuous field has the same value on both sides
    u = X.Basis(m, m.elem()).project(lambda x: x[0] ** 2 + x[-1])
    assert np.allclose(np.asarray(b0.interpolate(u)), np.asarray(b1.interpolate(u)), rtol=0, atol=1e-12)
    # quadrature data of one side is accepted on the other
    q = b1.interpolate(u).value
    s = X.Functional(lambda w: w.q).assemble(b0, q=q)
    assert np.isclose(float(s), float(X.Functional(lambda w: w.u).assemble(b0, u=b0.interpolate(u))))


def test_side_one_requires_interior_facets():
    m = X.MeshTri().refined(1)
    with pytest.raises(ValueError, match="side"):
        X.InteriorFacetBasis(m, X.ElementTriP1(), facets=m.boundary_facets(), side=1).N


def test_cross_side_blocks():
    """The (side i trial, side j test) blocks of u * v: every entry couples
    the DOFs of the two elements of a facet."""
    m = X.MeshTri().refined(2)
    e = X.ElementTriP0()
    b = [X.InteriorFacetBasis(m, e, side=i) for i in (0, 1)]
    one = X.BilinearForm(lambda u, v, w: u * v)
    f = b[0].find
    length = np.asarray(b[0].dx).sum(axis=1)
    for i in (0, 1):
        for j in (0, 1):
            A = one.assemble(b[i], b[j]).toarray()
            ref = np.zeros((m.nelements, m.nelements))
            np.add.at(ref, (m.f2t[j, f], m.f2t[i, f]), length)
            assert np.allclose(A, ref, rtol=0, atol=1e-14), (i, j)


def _perm(sb, xb):
    key = {tuple(np.round(c, 11)): i for i, c in enumerate(sb.doflocs.T)}
    return np.array([key[tuple(np.round(c, 11))] for c in xb.doflocs.T])


def _dg(lib, m, e):
    H = importlib.import_module(lib.__name__ + ".helpers")
    fb = lib.InteriorFacetBasis(m, e, side=0) @ lib.InteriorFacetBasis(m, e, side=1)

    def dgform(u1, u2, v1, v2, w):
        ju, jv = u1 - u2, v1 - v2
        mu = 0.5 * (H.dot(H.grad(u1), w.n) + H.dot(H.grad(u2), w.n))
        mv = 0.5 * (H.dot(H.grad(v1), w.n) + H.dot(H.grad(v2), w.n))
        return ju * jv / (1e-3 * w.h) - mu * jv - mv * ju + w.x[0] * u2 * v1

    def rhs(v1, v2, w):
        return (v1 - 2 * v2) * w.x[1]
    return lib.BilinearForm(dgform).assemble(fb), lib.LinearForm(rhs).assemble(fb), fb


@pytest.mark.parametrize("M,E,n", MESHES)
def test_side_pair_vs_skfem(M, E, n):
    sk = pytest.importorskip("skfem")
    sm = getattr(sk, M)().refined(n)
    m = getattr(X, M)(sm.p, sm.t)
    A, f, sfb = _dg(sk, sm, getattr(sk, E)())
    B, g, fb = _dg(X, m, getattr(X, E)())
    assert fb.N == sfb.N and fb.Nbfun == sfb.Nbfun
    p = _perm(sk.Basis(sm, getattr(sk, E)()), X.Basis(m, getattr(X, E)()))
    A = A.toarray()[np.ix_(p, p)]
    assert np.allclose(B.toarray(), A, rtol=0, atol=1e-10 * np.abs(A).max())
    assert np.allclose(np.asarray(g), f[p], rtol=0, atol=1e-13)


def test_stacked_composite_basis():
    m = X.MeshTri().refined(2)
    # the same quadrature on both bases
    b0 = X.InteriorFacetBasis(m, X.ElementTriP1(), side=0, intorder=2)
    b1 = X.InteriorFacetBasis(m, X.ElementTriP0(), side=1, intorder=2)
    cb = b0 * b1
    assert cb.N == b0.N + b1.N
    form = X.BilinearForm(lambda u, p, v, q, w: u * v + p * v + 2 * u * q)
    A = form.assemble(cb).toarray()
    blk = lambda f, u, v: X.BilinearForm(f).assemble(u, v).toarray()  # noqa: E731
    assert np.allclose(A[:b0.N, :b0.N], blk(lambda u, v, w: u * v, b0, b0))
    assert np.allclose(A[:b0.N, b0.N:], blk(lambda u, v, w: u * v, b1, b0))
    assert np.allclose(A[b0.N:, :b0.N], blk(lambda u, v, w: 2 * u * v, b0, b1))
    assert np.allclose(A[b0.N:, b0.N:], 0)
    x = np.arange(cb.N, dtype=float)
    parts = cb.split(x)
    assert np.array_equal(parts[0][0], x[:b0.N]) and parts[1][1] is b1
    with pytest.raises(ValueError, match="same element"):
        b0 @ b1


def test_estimator_vs_skfem():
    """The error estimator of scikit-fem's ex22: interior residual and the
    jumps of the normal derivative, with fields from both sides."""
    sk = pytest.importorskip("skfem")

    def estimator(lib, m, e, u):
        H = importlib.import_module(lib.__name__ + ".helpers")
        basis = lib.Basis(m, e)
        eta_k = lib.Functional(lambda w: w.h ** 2 * (1 + w.x[0]) ** 2).elemental(basis, w=basis.interpolate(u))
        fb = [lib.InteriorFacetBasis(m, e, side=i) for i in [0, 1]]
        w = {"u" + str(i + 1): fb[i].interpolate(u) for i in [0, 1]}
        eta_e = lib.Functional(lambda w: w.h * H.dot(H.grad(w["u1"]) - H.grad(w["u2"]), w.n) ** 2).elemental(
            fb[0], **w)
        tmp = np.zeros(m.facets.shape[1])
        np.add.at(tmp, fb[0].find, eta_e)
        return eta_k + np.sum(0.5 * tmp[m.t2f], axis=0)

    sm = sk.MeshTri.init_lshaped().refined(2)
    m = X.MeshTri.init_lshaped().refined(2)
    # the refined meshes are numbered differently: DOFs and elements are
    # matched through their coordinates
    for E in ("ElementTriP1", "ElementTriP2"):
        sb, xb = sk.Basis(sm, getattr(sk, E)()), X.Basis(m, getattr(X, E)())
        u = np.sin(3 * sb.doflocs[0]) * np.cos(2 * sb.doflocs[1])
        a = estimator(sk, sm, getattr(sk, E)(), u)
        b = estimator(X, m, getattr(X, E)(), u[_perm(sb, xb)])
        key = lambda mesh: {tuple(np.round(c, 11)): i for i, c in enumerate(mesh.p[:, mesh.t].mean(axis=1).T)}  # noqa
        ks, kx = key(sm), key(m)
        order = np.array([ks[k] for k in kx])
        assert np.allclose(b, a[order], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("E", ["ElementTriP0", "ElementTriP1"])
def test_asm_lists_and_jump_vs_skfem(E):
    sk = pytest.importorskip("skfem")
    from skfem.helpers import jump as sjump
    sm = sk.MeshTri().refined(2)
    m = X.MeshTri(sm.p, sm.t)

    def form(J):
        def f(u, v, w):
            ju, jv = J(w, u, v)
            return ju * jv * (1 + w.x[0]) + u * v
        return f
    sfb = [sk.InteriorFacetBasis(sm, getattr(sk, E)(), side=i) for i in (0, 1)]
    xfb = [X.InteriorFacetBasis(m, getattr(X, E)(), side=i) for i in (0, 1)]
    A = sk.asm(sk.BilinearForm(form(sjump)), sfb, sfb).toarray()
    B = X.asm(X.BilinearForm(form(jump)), xfb, xfb).toarray()
    p = _perm(sk.Basis(sm, getattr(sk, E)()), X.Basis(m, getattr(X, E)()))
    assert np.allclose(B, A[np.ix_(p, p)], rtol=0, atol=1e-13)
    # without w.idx, jump returns its arguments
    w = X.forms.FormExtraParams(2, "cell", {})
    assert jump(w, 1.0, 2.0) == (1.0, 2.0)


def test_jump_keeps_gradients():
    m = X.MeshTri().refined(1)
    fb = [X.InteriorFacetBasis(m, X.ElementTriP1(), side=i) for i in (0, 1)]
    f = X.BilinearForm(lambda u, v, w: dot(grad(jump(w, u)), w.n) * v)
    A = X.asm(f, fb, fb[0]).toarray()
    B = (X.BilinearForm(lambda u, v, w: dot(grad(u), w.n) * v).assemble(fb[0]).toarray()
         - X.BilinearForm(lambda u, v, w: dot(grad(u), w.n) * v).assemble(fb[1], fb[0]).toarray())
    assert np.allclose(A, B)


def test_cell_basis_boundary():
    m = X.MeshTri().refined(2).with_defaults()
    b = X.Basis(m, X.ElementTriP2())
    fb = b.boundary("left")
    assert isinstance(fb, X.FacetBasis) and fb.elem is b.elem
    assert np.isclose(float(X.Functional(lambda w: 1.0 + 0 * w.x[0]).assemble(fb)), 1.0)
    assert len(b.boundary().find) == len(m.boundary_facets())
