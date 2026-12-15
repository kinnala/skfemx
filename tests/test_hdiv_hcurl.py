"""H(div) and H(curl) elements: Raviart-Thomas, BDM, Nedelec of the first
and second kind on simplices, RTCF and NCE on quadrilaterals and hexahedra,
the Piola maps, div/curl in forms, traces on facets, probes and sampling.
scikit-fem is the oracle where installed."""

import numpy as np
import pytest

import skfemx as fx
from skfemx.helpers import curl, div, dot, grad

PI = np.pi
MESHES = {"tri": fx.MeshTri, "quad": fx.MeshQuad, "tet": fx.MeshTet, "hex": fx.MeshHex}


def shuffled(m, seed=0, distort=0.0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(m.p.shape[1])
    p, t = np.ascontiguousarray(m.p[:, perm]), np.ascontiguousarray(np.argsort(perm)[m.t])
    if distort:
        p = p + distort * np.sin(3 * p[::-1]) * np.sin(2 * p)
    return p, t


def _pair(cell, n, seed=0, distort=0.0):
    skfem = pytest.importorskip("skfem")
    sm = {"tri": skfem.MeshTri, "quad": skfem.MeshQuad, "tet": skfem.MeshTet, "hex": skfem.MeshHex}[cell]().refined(n)
    p, t = shuffled(sm, seed, distort)
    return skfem, type(sm)(p, t, sort_t=False), MESHES[cell](p, t)


def _perm(bs, bx):
    perm = np.zeros(bx.N, dtype=np.int64)
    perm[np.asarray(bx.element_dofs).ravel()] = bs.element_dofs.ravel()
    assert np.array_equal(np.sort(perm), np.arange(bx.N))
    return perm


def _rel(a, b):
    return np.abs(a - b).max() / np.abs(a).max()


def _curlcurl(cell, sk):
    H = __import__("skfem.helpers", fromlist=["x"]) if sk else __import__("skfemx.helpers", fromlist=["x"])
    if cell in ("tet", "hex"):
        return lambda u, v, w: H.dot(H.curl(u), H.curl(v))
    return lambda u, v, w: H.curl(u) * H.curl(v)


def _divdiv(sk):
    H = __import__("skfem.helpers", fromlist=["x"]) if sk else __import__("skfemx.helpers", fromlist=["x"])
    return lambda u, v, w: H.div(u) * H.div(v)


# scikit-fem's classes: (cell, name, args, refinements)
SKFEM = [
    ("tri", "ElementTriRT1", (), 2), ("tri", "ElementTriRT", (2,), 2), ("tri", "ElementTriRT", (3,), 1),
    ("tri", "ElementTriBDM", (1,), 2), ("tri", "ElementTriBDM", (3,), 1), ("tri", "ElementTriRT2", (), 2),
    ("tri", "ElementTriBDM1", (), 2), ("tri", "ElementTriN1", (), 2), ("tri", "ElementTriN2", (), 2),
    ("tri", "ElementTriN3", (), 1), ("tet", "ElementTetRT1", (), 1), ("tet", "ElementTetN1", (), 1),
    ("tet", "ElementTetN2", (), 1), ("quad", "ElementQuadRT1", (), 2), ("quad", "ElementQuadN1", (), 2),
    ("hex", "ElementHexRT1", (), 1), ("hex", "ElementHexN1", (), 1), ("hex", "ElementHexN2", (), 1),
    ("tri", "ElementTriRT0", (), 2), ("tet", "ElementTetN0", (), 1),
]


@pytest.mark.parametrize("cell, name, args, n", SKFEM, ids=[c[1] + "".join(map(str, c[2])) for c in SKFEM])
def test_vs_skfem(cell, name, args, n):
    """Mass and div-div / curl-curl matrices (on distorted quads and hexes
    too), probes, interpolated fields, projections and boundary DOFs."""
    distort = 0.04 if cell in ("quad", "hex") else 0.0
    skfem, S, X = _pair(cell, n, seed=1, distort=distort)
    if name.endswith("0"):
        pytest.importorskip("skfem")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            es = getattr(skfem, name)(*args)
    else:
        es = getattr(skfem, name)(*args)
    ex = getattr(fx, name)(*args)
    bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
    assert bs.N == bx.N
    P = _perm(bs, bx)
    hdiv = "RT" in name or "BDM" in name
    from skfem.helpers import dot as sdot
    for fs, fr in [(lambda u, v, w: sdot(u, v), lambda u, v, w: dot(u, v)),
                   (_divdiv(True), _divdiv(False)) if hdiv else (_curlcurl(cell, True), _curlcurl(cell, False))]:
        A = skfem.BilinearForm(fs).assemble(bs).toarray()[np.ix_(P, P)]
        B = fx.BilinearForm(fr).assemble(bx).toarray()
        assert _rel(A, B) < 1e-12
    rng = np.random.default_rng(2)
    xs = rng.standard_normal(bs.N)
    pts = 0.1 + 0.8 * rng.random((X.dim(), 20))
    if cell in ("tri", "tet"):
        pts = pts / (1.0 + pts.sum(axis=0))
    if distort:
        pts = pts + distort * np.sin(3 * pts[::-1]) * np.sin(2 * pts)
    a, b = bs.probes(pts) @ xs, np.asarray(bx.probes(pts) @ xs[P])
    assert _rel(a, b) < 1e-12
    if hdiv:
        Js = skfem.Functional(lambda w: sdot(w.u, w.u) + __import__("skfem.helpers", fromlist=["x"]).div(w.u) ** 2).assemble(bs, u=bs.interpolate(xs))
        Jx = float(fx.Functional(lambda w: dot(w.u, w.u) + div(w.u) ** 2).assemble(bx, u=bx.interpolate(xs[P])))
    else:
        c = _curlcurl(cell, True)
        cx = _curlcurl(cell, False)
        Js = skfem.Functional(lambda w: sdot(w.u, w.u) + c(w.u, w.u, w)).assemble(bs, u=bs.interpolate(xs))
        Jx = float(fx.Functional(lambda w: dot(w.u, w.u) + cx(w.u, w.u, w)).assemble(bx, u=bx.interpolate(xs[P])))
    assert abs(Js - Jx) < 1e-11 * abs(Js)
    Ds, Dx = bs.get_dofs().all(), np.asarray(bx.get_dofs().all())
    assert np.array_equal(np.sort(P[Dx]), np.sort(Ds))
    # polynomial data, integrated exactly by both default rules on affine cells
    f = (lambda x: np.array([x[1], x[0] * x[1]] + ([1.0 + x[0]] if X.dim() == 3 else [])))
    assert _rel(bs.project(f)[P], np.asarray(bx.project(f))) < (1e-6 if distort else 1e-11)


@pytest.mark.parametrize("cell, name, hdiv", [("tri", "ElementTriRT1", True), ("tri", "ElementTriN2", False),
                                              ("tet", "ElementTetRT1", True), ("tet", "ElementTetN2", False),
                                              ("quad", "ElementQuadRT1", True), ("hex", "ElementHexN1", False)])
def test_facet_traces_vs_skfem(cell, name, hdiv):
    skfem, S, X = _pair(cell, 2 if cell in ("tri", "quad") else 1, seed=3)
    from skfem.helpers import dot as sdot
    es, ex = getattr(skfem, name)(), getattr(fx, name)()
    fs, fr = skfem.FacetBasis(S, es), fx.FacetBasis(X, ex)
    P = _perm(skfem.Basis(S, es), fx.Basis(X, ex))
    if hdiv:
        A = skfem.BilinearForm(lambda u, v, w: sdot(u, w.n) * sdot(v, w.n) * (1 + w.x[0])).assemble(fs).toarray()
        B = fx.BilinearForm(lambda u, v, w: dot(u, w.n) * dot(v, w.n) * (1 + w.x[0])).assemble(fr).toarray()
    else:
        A = skfem.BilinearForm(lambda u, v, w: sdot(u, v) - sdot(u, w.n) * sdot(v, w.n)).assemble(fs).toarray()
        B = fx.BilinearForm(lambda u, v, w: dot(u, v) - dot(u, w.n) * dot(v, w.n)).assemble(fr).toarray()
    assert _rel(A[np.ix_(P, P)], B) < 1e-12


def test_mixed_composite_vs_skfem():
    skfem, S, X = _pair("tri", 3, seed=5)
    from skfem.helpers import div as sdiv, dot as sdot
    es, ex = skfem.ElementTriRT1() * skfem.ElementTriP0(), fx.ElementTriRT1() * fx.ElementTriP0()
    bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
    P = _perm(bs, bx)
    A = skfem.BilinearForm(lambda s, u, t, v, w: sdot(s, t) + sdiv(s) * v + sdiv(t) * u).assemble(bs).toarray()
    B = fx.BilinearForm(lambda s, u, t, v, w: dot(s, t) + div(s) * v + div(t) * u).assemble(bx).toarray()
    assert _rel(A[np.ix_(P, P)], B) < 1e-12


FAMILIES = [(c, f, k) for k in (1, 2, 3) for c, f in [
    ("tri", "ElementTriRT"), ("tri", "ElementTriBDM"), ("tri", "ElementTriN"), ("tri", "ElementTriNedelec2"),
    ("tet", "ElementTetRT"), ("tet", "ElementTetBDM"), ("tet", "ElementTetN"), ("tet", "ElementTetNedelec2"),
    ("quad", "ElementQuadRT"), ("quad", "ElementQuadN"), ("hex", "ElementHexRT"), ("hex", "ElementHexN")]
    if not (k == 3 and c == "hex")]


@pytest.mark.parametrize("cell, name, k", FAMILIES, ids=[f"{c[1]}({c[2]})" for c in FAMILIES])
def test_conformity(cell, name, k):
    """The normal (H(div)) or tangential (H(curl)) component of a random
    field is continuous across every interior facet, in random orientations
    and on distorted quadrilaterals and hexahedra."""
    m0 = MESHES[cell]().refined(1)
    p, t = shuffled(m0, seed=k, distort=0.04 if cell in ("quad", "hex") else 0.0)
    m = MESHES[cell](p, t)
    e = getattr(fx, name)(k)
    b = fx.Basis(m, e)
    x = np.random.default_rng(k).standard_normal(b.N)
    fb = [fx.InteriorFacetBasis(m, e, side=i) for i in (0, 1)]
    u0, u1 = fb[0].interpolate(x), fb[1].interpolate(x)
    if e.provides == ("div",):
        jump = fx.Functional(lambda w: dot(w.a - w.b, w.n) ** 2).assemble(fb[0], a=u0, b=u1)
    else:
        def tangential(w):
            j = w.a - w.b
            t = j - dot(j, w.n) * w.n
            return dot(t, t)
        jump = fx.Functional(tangential).assemble(fb[0], a=u0, b=u1)
    size = fx.Functional(lambda w: dot(w.a, w.a)).assemble(fb[0], a=u0)
    assert float(jump) < 1e-24 * float(size)


def _dg(cell, k):
    """Discontinuous P_k (simplices) or Q_k (tensor cells)."""
    if k == 0:
        return {"tri": fx.ElementTriP0(), "quad": fx.ElementQuad0(), "tet": fx.ElementTetP0(), "hex": fx.ElementHex0()}[cell]
    return fx.ElementDG({"tri": fx.ElementTriP, "quad": fx.ElementQuadP, "tet": fx.ElementTetP, "hex": fx.ElementHexP}[cell](k))


def _residual(target, expr, **fields):
    """The squared L2 distance of ``expr(w)`` (with the DOF fields) to its
    L2 projection onto ``target``, and the squared norm of ``expr``."""
    M = fx.BilinearForm(lambda u, v, w: dot(u, v) if u.shape else u * v).assemble(target)
    b = fx.LinearForm(lambda v, w: dot(expr(w), v) if v.shape else expr(w) * v).assemble(target, **fields)
    y = np.asarray(fx.solve(M, b))

    def sq(e):
        return dot(e, e) if e.shape else e * e

    err = fx.Functional(lambda w: sq(expr(w) - w.yh)).assemble(target, yh=target.interpolate(y), **fields)
    size = fx.Functional(lambda w: sq(expr(w))).assemble(target, **fields)
    return float(err), float(size)


@pytest.mark.parametrize("cell, k", [(c, k) for c in ("tri", "tet", "quad", "hex") for k in (1, 2, 3) if not (c == "hex" and k == 3)])
def test_de_rham(cell, k):
    """div RT_k = P_{k-1} (Q_{k-1} on tensor cells), curl N1_k in RT_k (3D)
    or in P_{k-1} (2D), grad P_k in N1_k: the L2 projections of the div,
    curl and grad of random fields onto the next space of the sequence are
    exact."""
    m = MESHES[cell]().refined(1)
    rng = np.random.default_rng(k)
    RT = {"tri": fx.ElementTriRT, "quad": fx.ElementQuadRT, "tet": fx.ElementTetRT, "hex": fx.ElementHexRT}[cell](k)
    N = {"tri": fx.ElementTriN, "quad": fx.ElementQuadN, "tet": fx.ElementTetN, "hex": fx.ElementHexN}[cell](k)
    H1 = {"tri": fx.ElementTriP, "quad": fx.ElementQuadP, "tet": fx.ElementTetP, "hex": fx.ElementHexP}[cell](k)
    io = 2 * k + 2
    br, bn, bh = fx.Basis(m, RT, intorder=io), fx.Basis(m, N, intorder=io), fx.Basis(m, H1, intorder=io)
    bd = fx.Basis(m, _dg(cell, k - 1), intorder=io)
    ur = br.interpolate(rng.standard_normal(br.N))
    un = bn.interpolate(rng.standard_normal(bn.N))
    uh = bh.interpolate(rng.standard_normal(bh.N))
    for target, expr, f in [(bd, lambda w: div(w.f), ur),
                            (br if cell in ("tet", "hex") else bd, lambda w: curl(w.f), un),
                            (bn, lambda w: grad(w.f), uh)]:
        err, size = _residual(target, expr, f=f)
        assert err < 1e-20 * size, (target.elem, err, size)


def _mixed_poisson(cell, k, n):
    m = MESHES[cell]().refined(n)
    d = m.dim()

    def g(t, der=0):
        if der == 0:
            return np.sin(PI * t) * np.exp(t)
        if der == 1:
            return (PI * np.cos(PI * t) + np.sin(PI * t)) * np.exp(t)
        return ((1 - PI ** 2) * np.sin(PI * t) + 2 * PI * np.cos(PI * t)) * np.exp(t)

    def prod(x, i, der):
        r = 1.0
        for j in range(d):
            r = r * g(x[j], der if j == i else 0)
        return r

    RT = {"tri": fx.ElementTriRT, "quad": fx.ElementQuadRT, "tet": fx.ElementTetRT, "hex": fx.ElementHexRT}[cell](k)
    b = fx.Basis(m, RT * _dg(cell, k - 1), intorder=2 * k + 2)
    A = fx.BilinearForm(lambda s, u, t, v, w: dot(s, t) + u * div(t) + div(s) * v).assemble(b)
    F = fx.LinearForm(lambda t, v, w: sum(prod(w.x, i, 2) for i in range(d)) * v).assemble(b)
    x = np.asarray(fx.solve(A, F))
    bs, bu = b.split_bases()
    xs, xu = [x[i] for i in b.split_indices()]
    eu = float(fx.Functional(lambda w: (w.uh - prod(w.x, -1, 0)) ** 2).assemble(bu, uh=bu.interpolate(xu)))
    es = float(fx.Functional(lambda w: sum((w.s[i] - prod(w.x, i, 1)) ** 2 for i in range(d))).assemble(
        bs, s=bs.interpolate(xs)))
    return np.sqrt(eu), np.sqrt(es)


def _maxwell(cell, k, n):
    m = MESHES[cell]().refined(n)
    d = m.dim()
    s = lambda t: np.sin(PI * t)  # noqa: E731
    if d == 2:
        E, lam = (lambda x: [s(x[1]), s(x[0])]), PI ** 2
    else:
        E, lam = (lambda x: [s(x[1]) * s(x[2]), s(x[0]) * s(x[2]), s(x[0]) * s(x[1])]), 2 * PI ** 2
    N = {"tri": fx.ElementTriN, "quad": fx.ElementQuadN, "tet": fx.ElementTetN, "hex": fx.ElementHexN}[cell](k)
    b = fx.Basis(m, N, intorder=2 * k + 2)
    cc = _curlcurl(cell, False)
    A = fx.BilinearForm(lambda u, v, w: cc(u, v, w) + dot(u, v)).assemble(b)
    F = fx.LinearForm(lambda v, w: (lam + 1) * sum(E(w.x)[i] * v[i] for i in range(d))).assemble(b)
    x = fx.solve(*fx.condense(A, F, D=b.get_dofs()))
    e = float(fx.Functional(lambda w: sum((w.E[i] - E(w.x)[i]) ** 2 for i in range(d))).assemble(b, E=b.interpolate(x)))
    return np.sqrt(e)


RATES = [(c, k) for c in ("tri", "quad") for k in (1, 2, 3, 4)] + [(c, k) for c in ("tet", "hex") for k in (2, 3, 4)]


@pytest.mark.parametrize("cell, k", RATES)
def test_rates(cell, k):
    """Mixed Poisson (RT_k x discontinuous P_{k-1}) and Maxwell (first-kind
    Nedelec) converge at the rate k in L2 (coarse 3D meshes: a margin)."""
    ns = (2, 3) if cell in ("tri", "quad") else (1, 2)
    margin = 0.15 if cell in ("tri", "quad") else 0.4
    e = [_mixed_poisson(cell, k, n) for n in ns]
    for i in range(2):
        assert np.log2(e[0][i] / e[1][i]) > k - margin, (cell, k, e)
    em = [_maxwell(cell, k, n) for n in ns]
    assert np.log2(em[0] / em[1]) > k - margin, (cell, k, em)


def test_sampling_matches_probes():
    for M, E in [(fx.MeshTri, fx.ElementTriRT(3)), (fx.MeshTet, fx.ElementTetN(2)), (fx.MeshQuad, fx.ElementQuadN(2)),
                 (fx.MeshHex, fx.ElementHexRT(2))]:
        m = M().refined(1)
        p, t = shuffled(m, 1, 0.03 if M in (fx.MeshQuad, fx.MeshHex) else 0.0)
        m = M(p, t)
        b = fx.Basis(m, E)
        x = np.random.default_rng(0).standard_normal(b.N)
        d = m.dim()
        X = np.ascontiguousarray(0.1 + 0.2 * np.random.default_rng(1).random((d, 5)))
        P, V, _ = b._core.sample(x, X, list(range(m.t.shape[1])), grads=False)
        pr = np.asarray(b.probes(np.ascontiguousarray(np.asarray(P).T)) @ x).reshape(d, -1)
        assert np.abs(np.asarray(V).reshape(d, -1) - pr).max() < 1e-12
        data = b.sample(x)
        assert data.point_data["u"].shape[1] == d


def test_errors_and_names():
    m = fx.MeshQuad().refined(1)
    m = fx.MeshQuad(m.p + 0.03 * np.sin(3 * m.p[::-1]), m.t)
    b = fx.Basis(m, fx.ElementQuadRT(2))
    with pytest.raises(ValueError, match="affine"):
        fx.BilinearForm(lambda u, v, w: dot(grad(u)[0], grad(v)[0])).assemble(b).evaluate()
    with pytest.raises(ValueError, match="scalar element"):
        fx.ElementVector(fx.ElementTriRT1())
    with pytest.raises(ValueError, match="scalar element"):
        fx.ElementDG(fx.ElementTriN1())
    bt = fx.Basis(fx.MeshTri(), fx.ElementTriRT(2))
    assert bt.dofnames()[:2] == ["u^n", "u^n"] and repr(fx.ElementTriRT(2)) == "ElementTriRT(2)"
    assert repr(fx.ElementTetN2()) == "ElementTetN2()" and fx.ElementTetN0 is fx.ElementTetN1
    # gradients on affine cells: the trace of grad equals the provided div,
    # its antisymmetric part the provided curl
    for M, E in [(fx.MeshTri, fx.ElementTriRT(2)), (fx.MeshTet, fx.ElementTetBDM(2)), (fx.MeshTri, fx.ElementTriN(3)),
                 (fx.MeshTet, fx.ElementTetN(2))]:
        mt = M().refined(1)
        bt = fx.Basis(mt, E)
        u = bt.interpolate(np.random.default_rng(0).standard_normal(bt.N))
        d = mt.dim()
        if E.provides == ("div",):
            e = fx.Functional(lambda w: (div(w.u) - sum(grad(w.u)[i][i] for i in range(d))) ** 2).assemble(bt, u=u)
            n = fx.Functional(lambda w: div(w.u) ** 2).assemble(bt, u=u)
        elif d == 2:
            e = fx.Functional(lambda w: (curl(w.u) - grad(w.u)[1][0] + grad(w.u)[0][1]) ** 2).assemble(bt, u=u)
            n = fx.Functional(lambda w: curl(w.u) ** 2).assemble(bt, u=u)
        else:
            def diff(w):
                g, c = grad(w.u), curl(w.u)
                r = [c[0] - (g[2][1] - g[1][2]), c[1] - (g[0][2] - g[2][0]), c[2] - (g[1][0] - g[0][1])]
                return sum(x * x for x in r)
            e = fx.Functional(diff).assemble(bt, u=u)
            n = fx.Functional(lambda w: dot(curl(w.u), curl(w.u))).assemble(bt, u=u)
        assert float(e) < 1e-24 * float(n)


def test_entity_dof_arrays_vs_skfem():
    skfem = pytest.importorskip("skfem")
    for M, Es, Ex in [("MeshTet", skfem.ElementTetP2(), fx.ElementTetP2()), ("MeshHex", skfem.ElementHex2(), fx.ElementHex2()),
                      ("MeshTri", skfem.ElementVector(skfem.ElementTriP1()), fx.ElementVector(fx.ElementTriP1()))]:
        sm = getattr(skfem, M)().refined(1)
        bs, bx = skfem.Basis(sm, Es), fx.Basis(getattr(fx, M)(sm.p, sm.t), Ex)
        assert np.array_equal(bs.nodal_dofs, bx.nodal_dofs)
        for k in ("edge_dofs", "facet_dofs", "interior_dofs"):
            if getattr(bs, k).size:
                assert getattr(bs, k).shape == getattr(bx, k).shape
