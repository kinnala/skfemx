"""Generic element definitions: high-order Lagrange (ElementTriP3/P4,
ElementTriP(p), ElementTetP(p), ElementLinePp(p), ElementQuadP(p),
ElementHexP(p)), ElementDG, Mini, Crouzeix-Raviart, CCR and bubbles, and the
orientation of the entity DOFs. scikit-fem is the oracle where installed."""

import numpy as np
import pytest

import skfemx as fx
from skfemx.helpers import dot, grad

MESHES = {"line": lambda: fx.MeshLine(np.linspace(0.0, 1.0, 5)), "tri": fx.MeshTri, "quad": fx.MeshQuad,
          "tet": fx.MeshTet, "hex": fx.MeshHex}


def shuffled(m, seed=0):
    """The mesh with randomly renumbered vertices, so that the edges and
    faces of the elements appear in every orientation."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(m.p.shape[1])
    return np.ascontiguousarray(m.p[:, perm]), np.ascontiguousarray(np.argsort(perm)[m.t])


# (mesh, element name, args, refinements)
CASES = [
    ("tri", "ElementTriP3", (), 3), ("tri", "ElementTriP4", (), 2), ("tri", "ElementTriP", (1,), 2),
    ("tri", "ElementTriP", (2,), 2), ("tri", "ElementTriP", (5,), 2), ("tri", "ElementTriP", (8,), 1),
    ("tet", "ElementTetP", (2,), 1), ("tet", "ElementTetP", (3,), 2), ("tet", "ElementTetP", (5,), 1),
    ("tet", "ElementTetP", (7,), 0),
    ("line", "ElementLinePp", (1,), 2), ("line", "ElementLinePp", (6,), 2),
    ("quad", "ElementQuadP", (1,), 2), ("quad", "ElementQuadP", (3,), 2), ("quad", "ElementQuadP", (5,), 1),
    ("tri", "ElementTriMini", (), 3), ("tet", "ElementTetMini", (), 2), ("line", "ElementLineMini", (), 2),
    ("tri", "ElementTriCR", (), 3), ("tet", "ElementTetCR", (), 2), ("tri", "ElementTriCCR", (), 3),
    ("tet", "ElementTetCCR", (), 2), ("tri", "ElementTriBubble", (), 2), ("tet", "ElementTetBubble", (), 1),
    ("line", "ElementLineBubble", (), 2),
    ("tri", "ElementTriP1DG", (), 2), ("quad", "ElementQuad1DG", (), 2), ("hex", "ElementHex1DG", (), 1),
    ("line", "ElementLineP1DG", (), 2),
]


def _pair(cell, name, args, n, seed=0):
    skfem = pytest.importorskip("skfem")
    sm = {"line": lambda: skfem.MeshLine(np.linspace(0.0, 1.0, 5)), "tri": skfem.MeshTri,
          "quad": skfem.MeshQuad, "tet": skfem.MeshTet, "hex": skfem.MeshHex}[cell]().refined(n)
    p, t = shuffled(sm, seed)
    S = skfem.MeshLine(p, t) if cell == "line" else type(sm)(p, t, sort_t=False)
    X = {"line": fx.MeshLine, "tri": fx.MeshTri, "quad": fx.MeshQuad, "tet": fx.MeshTet, "hex": fx.MeshHex}[cell](p, t)
    return skfem, S, X, getattr(skfem, name)(*args), getattr(fx, name)(*args)


def _perm(bs, bx):
    """skfemx DOF -> scikit-fem DOF (the global numbering of edges and
    facets differs; the local numbering and the elements agree)."""
    perm = np.zeros(bx.N, dtype=np.int64)
    perm[np.asarray(bx.element_dofs).ravel()] = bs.element_dofs.ravel()
    assert np.array_equal(np.sort(perm), np.arange(bx.N))
    return perm


@pytest.mark.parametrize("cell, name, args, n", CASES)
def test_matrices_vs_skfem(cell, name, args, n):
    skfem, S, X, es, ex = _pair(cell, name, args, n)
    from skfem.helpers import dot as sdot, grad as sgrad
    bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
    assert bs.N == bx.N
    perm = _perm(bs, bx)
    forms = [(lambda u, v, w: u * v, lambda u, v, w: u * v),
             (lambda u, v, w: sdot(sgrad(u), sgrad(v)), lambda u, v, w: dot(grad(u), grad(v))),
             (lambda u, v, w: (1.0 + w.x[0]) * sgrad(u)[0] * v, lambda u, v, w: (1.0 + w.x[0]) * grad(u)[0] * v)]
    for fs, fr in forms:
        A = skfem.BilinearForm(fs).assemble(bs).toarray()[np.ix_(perm, perm)]
        B = fx.BilinearForm(fr).assemble(bx).to_scipy().toarray()
        assert np.abs(A - B).max() <= 1e-12 * np.abs(A).max(), name
    f = skfem.LinearForm(lambda v, w: (1.0 + w.x[0]) * v).assemble(bs)[perm]
    g = np.asarray(fx.LinearForm(lambda v, w: (1.0 + w.x[0]) * v).assemble(bx))
    assert np.abs(f - g).max() <= 1e-12 * np.abs(f).max()
    # DOF locations (NaN for DOFs that are not point values) and names
    assert np.array_equal(np.isnan(bs.doflocs[:, perm]), np.isnan(bx.doflocs))
    assert np.nanmax(np.abs(bs.doflocs[:, perm] - bx.doflocs), initial=0.0) < 1e-14
    names = np.empty(bx.N, dtype=object)
    names[np.asarray(bx.element_dofs).ravel()] = np.array(bx.dofnames() * X.t.shape[1], dtype=object)[
        np.arange(bx.element_dofs.size).reshape(X.t.shape[1], -1).T.ravel()]
    assert set(names) == set(es.dofnames)


@pytest.mark.parametrize("cell, name, args, n", [c for c in CASES if "DG" not in c[1] and "Bubble" not in c[1]])
def test_interpolation_vs_skfem(cell, name, args, n):
    """probes, interpolation inside forms, projection and boundary DOFs on
    the same DOF vector."""
    skfem, S, X, es, ex = _pair(cell, name, args, n, seed=1)
    bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
    perm = _perm(bs, bx)
    rng = np.random.default_rng(2)
    xs = rng.standard_normal(bs.N)
    xx = xs[perm]
    pts = rng.random((X.dim(), 40))
    if cell in ("tri", "tet"):
        pts = pts / (1.0 + pts.sum(axis=0))
    Ps = bs.probes(pts)
    Px = bx.probes(pts)
    assert np.allclose(Ps @ xs, Px @ xx, atol=1e-11 * np.abs(xs).max())
    Js = skfem.Functional(lambda w: w.u ** 2 + w.x[0] * w.u.grad[0]).assemble(bs, u=bs.interpolate(xs))
    Jx = float(fx.Functional(lambda w: w.u ** 2 + w.x[0] * grad(w.u)[0]).assemble(bx, u=bx.interpolate(xx)))
    assert abs(Js - Jx) <= 1e-11 * abs(Js)
    # boundary DOFs
    Ds, Dx = bs.get_dofs().all(), bx.get_dofs().all()
    assert np.array_equal(np.sort(perm[np.asarray(Dx)]), np.sort(Ds))


TRACE_CASES = [("tri", fx.ElementTriP3()), ("tri", fx.ElementTriP4()), ("tri", fx.ElementTriP(6)),
               ("tet", fx.ElementTetP(3)), ("tet", fx.ElementTetP(5)), ("quad", fx.ElementQuadP(5)),
               ("hex", fx.ElementHexP(2)), ("hex", fx.ElementHexP(4)), ("tet", fx.ElementTetCCR()),
               ("tri", fx.ElementTriCCR()), ("tri", fx.ElementTriMini())]


@pytest.mark.parametrize("cell, e", TRACE_CASES, ids=[repr(c[1]) for c in TRACE_CASES])
def test_continuity_across_facets(cell, e):
    """The traces of a random field from both sides of every interior facet
    agree: the entity DOFs are oriented consistently in every orientation of
    the shared edges and faces."""
    m0 = MESHES[cell]().refined(2 if cell in ("tri", "quad") else 1)
    for seed in range(3):
        p, t = shuffled(m0, seed)
        m = type(m0)(p, t)
        b = fx.Basis(m, e)
        x = np.random.default_rng(seed).standard_normal(b.N)
        fb = [fx.InteriorFacetBasis(m, e, side=i) for i in (0, 1)]
        jump = fx.Functional(lambda w: (w.u0 - w.u1) ** 2).assemble(fb[0], u0=fb[0].interpolate(x),
                                                                    u1=fb[1].interpolate(x))
        size = fx.Functional(lambda w: w.u0 ** 2).assemble(fb[0], u0=fb[0].interpolate(x))
        assert float(jump) < 1e-24 * float(size), (seed, float(jump))


def test_dg_is_discontinuous():
    m = fx.MeshTri().refined(2)
    e = fx.ElementDG(fx.ElementTriP4())
    b = fx.Basis(m, e)
    assert b.N == m.t.shape[1] * 15
    assert repr(e) == "ElementDG(ElementTriP4())"
    x = np.random.default_rng(0).standard_normal(b.N)
    fb = [fx.InteriorFacetBasis(m, e, side=i) for i in (0, 1)]
    jump = fx.Functional(lambda w: (w.u0 - w.u1) ** 2).assemble(fb[0], u0=fb[0].interpolate(x), u1=fb[1].interpolate(x))
    assert float(jump) > 1e-3
    # block diagonal
    Mdg = np.asarray(fx.BilinearForm(lambda u, v, w: u * v).assemble(b).toarray())
    blocks = np.zeros_like(Mdg, dtype=bool)
    for e in np.asarray(b.element_dofs).T:
        blocks[np.ix_(e, e)] = True
    assert not Mdg[~blocks].any() and np.all(np.diag(Mdg) > 0)
    with pytest.raises(ValueError, match="scalar"):
        fx.ElementDG(fx.ElementVector(fx.ElementTriP1()))


def test_dg_vs_skfem_interior_facets():
    """ex07's building block: DG P4 with interior-facet terms."""
    skfem = pytest.importorskip("skfem")
    sm = skfem.MeshTri().refined(2)
    m = fx.MeshTri(sm.p, sm.t)
    es, ex = skfem.ElementDG(skfem.ElementTriP4()), fx.ElementDG(fx.ElementTriP4())
    fs = [skfem.InteriorFacetBasis(sm, es, side=i) for i in (0, 1)]
    fr = [fx.InteriorFacetBasis(m, ex, side=i) for i in (0, 1)]
    for i in (0, 1):
        for j in (0, 1):
            A = skfem.BilinearForm(lambda u, v, w: u * v + u.grad[0] * v).assemble(fs[j], fs[i]).toarray()
            B = fx.BilinearForm(lambda u, v, w: u * v + grad(u)[0] * v).assemble(fr[j], fr[i]).to_scipy().toarray()
            assert np.abs(A - B).max() < 1e-12 * np.abs(A).max()


def test_vector_and_composite():
    skfem = pytest.importorskip("skfem")
    from skfem.helpers import ddot as sddot, sym_grad as ssym
    from skfemx.helpers import ddot, sym_grad
    sm = skfem.MeshTri().refined(2)
    p, t = shuffled(sm, 3)
    S, X = skfem.MeshTri(p, t, sort_t=False), fx.MeshTri(p, t)
    for es, ex in [(skfem.ElementVector(skfem.ElementTriP3()), fx.ElementVector(fx.ElementTriP3())),
                   (skfem.ElementVector(skfem.ElementTriP(4)), fx.ElementVector(fx.ElementTriP(4)))]:
        bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
        perm = _perm(bs, bx)
        A = skfem.BilinearForm(lambda u, v, w: sddot(ssym(u), ssym(v))).assemble(bs).toarray()[np.ix_(perm, perm)]
        B = fx.BilinearForm(lambda u, v, w: ddot(sym_grad(u), sym_grad(v))).assemble(bx).to_scipy().toarray()
        assert np.abs(A - B).max() < 1e-12 * np.abs(A).max()
    # Taylor-Hood with a hierarchical velocity: composite with transforms
    es = skfem.ElementVector(skfem.ElementTriP(3)) * skfem.ElementTriP(2)
    ex = fx.ElementVector(fx.ElementTriP(3)) * fx.ElementTriP(2)
    bs, bx = skfem.Basis(S, es), fx.Basis(X, ex)
    perm = _perm(bs, bx)
    from skfem.helpers import div as sdiv
    from skfemx.helpers import div
    A = skfem.BilinearForm(lambda u, p, v, q, w: sddot(ssym(u), ssym(v)) - sdiv(u) * q - sdiv(v) * p).assemble(bs)
    B = fx.BilinearForm(lambda u, p, v, q, w: ddot(sym_grad(u), sym_grad(v)) - div(u) * q - div(v) * p).assemble(bx)
    A, B = A.toarray()[np.ix_(perm, perm)], B.to_scipy().toarray()
    assert np.abs(A - B).max() < 1e-12 * np.abs(A).max()


def test_mini_names_and_dofs():
    b = fx.Basis(fx.MeshTri().refined(1), fx.ElementTriMini())
    assert b.dofnames()[:4] == ["u", "u", "u", "NA"]
    m = b.mesh
    assert b.N == m.p.shape[1] + m.t.shape[1]
    # the boundary DOFs are the vertex DOFs on the boundary
    assert len(b.get_dofs().all()) == len(m.boundary_nodes())


def test_errors():
    with pytest.raises(ValueError, match="p < 1"):
        fx.ElementTriP(0)
    with pytest.raises(ValueError, match="not defined on MeshQuad1"):
        fx.Basis(fx.MeshQuad(), fx.ElementTriP(3)).N


@pytest.mark.parametrize("cell", ["line", "tri", "quad", "tet", "hex"])
def test_polynomials_reproduced(cell):
    """The space contains P_p (simplices) or Q_p (tensor cells): projection
    reproduces a polynomial of the degree to rounding."""
    p = 4 if cell in ("tet", "hex") else 6
    E = {"line": fx.ElementLinePp, "tri": fx.ElementTriP, "quad": fx.ElementQuadP, "tet": fx.ElementTetP,
         "hex": fx.ElementHexP}[cell](p)
    m = MESHES[cell]()
    m = m.refined(1)
    d = m.dim()

    def f(x):
        if cell in ("quad", "hex"):
            r = 1.0
            for i in range(d):
                r = r * (x[i] ** p + 0.5 * x[i] - 0.3)
            return r
        return (x[0] + 0.3 * x[d - 1] - 0.1) ** p + x[0] ** 2

    b = fx.Basis(m, E)
    u = np.asarray(b.project(f))
    e = fx.Functional(lambda w: (w.u - f(w.x)) ** 2).assemble(b, u=b.interpolate(u))
    assert float(e) < 1e-22


def _poisson_error(M, E, n, intorder=None):
    """L2 error of -Laplace u = f on the unit cell, u = prod sin(pi x_i) e^x_i."""
    m = M().refined(n) if n else M()
    b = fx.Basis(m, E, intorder=intorder)
    d = m.dim()

    def g(t):
        return np.sin(np.pi * t) * np.exp(t)

    def g2(t):
        return ((1.0 - np.pi ** 2) * np.sin(np.pi * t) + 2.0 * np.pi * np.cos(np.pi * t)) * np.exp(t)

    def u(x):
        r = 1.0
        for i in range(d):
            r = r * g(x[i])
        return r

    def lap(x):
        tot = 0.0
        for i in range(d):
            r = g2(x[i])
            for j in range(d):
                if j != i:
                    r = r * g(x[j])
            tot = tot + r
        return tot

    A = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    f = fx.LinearForm(lambda v, w: -lap(w.x) * v).assemble(b)
    x = fx.solve(*fx.condense(A, f, D=b.get_dofs()))
    e = fx.Functional(lambda w: (w.uh - u(w.x)) ** 2).assemble(b, uh=b.interpolate(x))
    return np.sqrt(float(e))


RATES = [("line", p, (1, 2)) for p in (1, 3, 5)] + [("line", 8, (0, 1))] + [("tri", p, (1, 2)) for p in (1, 2, 4, 6, 8)] \
    + [("quad", p, (1, 2)) for p in (1, 2, 4, 6, 8)] + [("tet", p, (1, 2)) for p in (1, 2, 3, 4, 6)] \
    + [("hex", p, (1, 2)) for p in (1, 2, 3, 5)]


@pytest.mark.parametrize("cell, p, ns", RATES)
def test_convergence_rates(cell, p, ns):
    """L2 errors of a smooth Poisson problem decrease at the rate p + 1
    (two meshes h, h/2; 3D on coarse meshes, hence the margin)."""
    M = {"line": lambda: fx.MeshLine(np.linspace(0.0, 1.0, 3)), "tri": fx.MeshTri, "quad": fx.MeshQuad,
         "tet": fx.MeshTet, "hex": fx.MeshHex}[cell]
    E = {"line": fx.ElementLinePp, "tri": fx.ElementTriP, "quad": fx.ElementQuadP, "tet": fx.ElementTetP,
         "hex": fx.ElementHexP}[cell](p)
    io = 2 * p + 2 if cell == "hex" else None
    e = [_poisson_error(M, E, n, io) for n in ns]
    rate = np.log2(e[0] / e[1])
    margin = {"line": 0.25, "tri": 0.5, "quad": 0.2, "tet": 0.5, "hex": 0.8}[cell]
    assert rate > p + 1 - margin, (cell, p, e, rate)


@pytest.mark.parametrize("name, ps", [("ElementTriP", range(1, 9)), ("ElementTetP", range(1, 7)),
                                      ("ElementLinePp", range(1, 9)), ("ElementQuadP", range(1, 7))])
def test_mass_condition_numbers_vs_skfem(name, ps):
    """The condition numbers of the reference mass matrices equal
    scikit-fem's (the bases are the same)."""
    skfem = pytest.importorskip("skfem")
    cell = {"ElementTriP": "tri", "ElementTetP": "tet", "ElementLinePp": "line", "ElementQuadP": "quad"}[name]
    S = {"tri": skfem.MeshTri1(np.array([[0., 1., 0.], [0., 0., 1.]]), np.array([[0], [1], [2]])),
         "tet": skfem.MeshTet1(np.array([[0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]),
                               np.array([[0], [1], [2], [3]])),
         "line": skfem.MeshLine(np.array([0., 1.])),
         "quad": skfem.MeshQuad1(np.array([[0., 1., 1., 0.], [0., 0., 1., 1.]]), np.array([[0], [1], [2], [3]]))}[cell]
    X = {"tri": fx.MeshTri, "tet": fx.MeshTet, "line": fx.MeshLine, "quad": fx.MeshQuad}[cell](S.p, S.t)
    for p in ps:
        bs, bx = skfem.Basis(S, getattr(skfem, name)(p)), fx.Basis(X, getattr(fx, name)(p))
        cs = np.linalg.cond(skfem.BilinearForm(lambda u, v, w: u * v).assemble(bs).toarray())
        cx = np.linalg.cond(fx.BilinearForm(lambda u, v, w: u * v).assemble(bx).to_scipy().toarray())
        assert abs(cs - cx) <= 1e-6 * cs, (p, cs, cx)


def test_hexp_conditioning_grows_slowly():
    """ElementHexP's mass matrix on the reference cell stays well conditioned
    (products of the ElementLinePp functions)."""
    m = fx.MeshHex()
    conds = []
    for p in range(1, 6):
        b = fx.Basis(m, fx.ElementHexP(p))
        conds.append(np.linalg.cond(fx.BilinearForm(lambda u, v, w: u * v).assemble(b).toarray()))
    lp = [np.linalg.cond(fx.BilinearForm(lambda u, v, w: u * v).assemble(
        fx.Basis(fx.MeshLine(np.array([0., 1.])), fx.ElementLinePp(p))).toarray()) for p in range(1, 6)]
    # the tensor product: the condition number is that of the 1D matrix cubed
    assert np.allclose(conds, np.array(lp) ** 3, rtol=1e-6)


def test_default_intorder():
    """2 * scikit-fem's maxdeg."""
    for e, k in [(fx.ElementTriP(5), 10), (fx.ElementQuadP(3), 18), (fx.ElementTriP3(), 6),
                 (fx.ElementTetMini(), 8), (fx.ElementHexP(2), 12), (fx.ElementDG(fx.ElementTriP4()), 8)]:
        assert 2 * e.maxdeg == k


@pytest.mark.parametrize("name", ["MeshLine", "MeshTri", "MeshQuad", "MeshTet", "MeshHex"])
def test_f2t_sides_as_skfem(name):
    """Side 0 of an interior facet is scikit-fem's ``f2t[0]``: the element
    where the facet comes first in the local-facet-major order of ``t2f``
    (InteriorFacetBasis(side=0), the normals of interior facets)."""
    skfem = pytest.importorskip("skfem")
    sm = getattr(skfem, name)().refined(2)
    p, t = shuffled(sm, 4)
    S = skfem.MeshLine(p, t) if name == "MeshLine" else getattr(skfem, name)(p, t, sort_t=False)
    m = getattr(fx, name)(p, t)
    fs = {tuple(sorted(S.facets[:, i])): i for i in range(S.facets.shape[1])}
    perm = np.array([fs[tuple(sorted(m.facets[:, i]))] for i in range(m.facets.shape[1])])
    assert np.array_equal(np.asarray(m.f2t), S.f2t[:, perm])


@pytest.mark.parametrize("e", [fx.ElementTriP3(), fx.ElementTriP(5), fx.ElementQuadP(4)], ids=repr)
def test_sampling_matches_probes(e):
    """The viewer's sampling (refinterp) uses the oriented basis: its values
    at the subdivision points equal the probes there."""
    m0 = fx.MeshTri().refined(2) if e.cell == "tri" else fx.MeshQuad().refined(2)
    p, t = shuffled(m0, 5)
    m = type(m0)(p, t)
    b = fx.Basis(m, e)
    x = np.random.default_rng(1).standard_normal(b.N)
    rm, v = b.refinterp(x, nrefs=2)
    pts = rm.p
    # points on element edges are shared: inside the domain the probes give
    # one of the (equal) traces
    assert np.allclose(np.asarray(b.probes(pts) @ x), v, atol=1e-10 * np.abs(v).max())
