"""Mesh.scaled, translated, morphed and smoothed: lazy, sharing the topology
and tags of the original mesh; scikit-fem as the oracle where installed."""

import numpy as np
import pytest

from skfemx import (Basis, BilinearForm, ElementTriP2, MeshHex, MeshLine, MeshQuad, MeshQuad2, MeshTet,
                    MeshTet2, MeshTri, MeshTri2)
from skfemx.helpers import dot, grad

LINEAR = [MeshLine, MeshTri, MeshQuad, MeshTet, MeshHex]


def _mesh(cls):
    return cls().refined(2)


@pytest.mark.parametrize("cls", LINEAR)
def test_scaled_translated_morphed(cls):
    m = _mesh(cls).with_defaults()
    d = m._gdim
    f = np.arange(1, d + 1) * 0.5
    s = m.scaled(f)
    assert not s.is_materialized
    assert np.array_equal(s.p, m.p * f[:, None])
    assert np.array_equal(s.t, m.t)
    assert np.array_equal(m.scaled(3.0).p, 3.0 * m.p)
    tr = m.translated(f)
    assert np.array_equal(tr.p, m.p + f[:, None])
    # one row per coordinate and node (e.g. a displacement)
    u = np.sin(m.p)
    assert np.array_equal(m.translated(u).p, m.p + u)
    assert np.array_equal(m.translated(lambda p: 2 * p).p, 3 * m.p)
    funcs = [lambda p: p[0] + p[-1] ** 2] + [None] * (d - 1)
    mo = m.morphed(*funcs)
    assert np.array_equal(mo.p[0], m.p[0] + m.p[-1] ** 2)
    assert np.array_equal(mo.p[1:], m.p[1:])
    # tags and topology are those of the original mesh
    for x in (s, tr, mo):
        assert x.boundaries.keys() == m.boundaries.keys()
        for k in m.boundaries:
            assert np.array_equal(x.boundaries[k], m.boundaries[k])
        assert np.array_equal(x.facets, m.facets) and np.array_equal(x.t2f, m.t2f)
        assert type(x) is type(m)
    with pytest.raises(ValueError, match="must match the mesh dimension"):
        m.scaled([1.0] * (d + 1))
    with pytest.raises(ValueError, match="must match the mesh dimension"):
        m.translated([1.0] * (d + 1))


def test_tags_evaluated_before_the_transform():
    # as in scikit-fem (ex13): predicates are evaluated on the original mesh
    m = MeshTri.init_tensor(np.linspace(1, 2, 5), np.linspace(0, np.pi / 2, 7)).with_boundaries({
        "ground": lambda x: x[1] == 0.0,
        "positive": lambda x: x[1] == np.pi / 2,
    })
    mm = m.morphed(lambda p: p[0] * np.cos(p[1]), lambda p: p[0] * np.sin(p[1]))
    assert np.array_equal(mm.boundaries["ground"], m.boundaries["ground"])
    x = mm.p[:, mm.facets[:, mm.boundaries["positive"]]]
    assert np.allclose(x[0], 0.0)
    # tags added after the transform see the new coordinates
    m2 = mm.with_boundaries({"axis": lambda x: np.isclose(x[0], 0.0)})
    assert np.array_equal(m2.boundaries["axis"], mm.boundaries["positive"])
    # and refinement carries all of them
    r = m2.refined(1)
    assert len(r.boundaries["positive"]) == 2 * len(m.boundaries["positive"])


def test_transforms_of_lazy_meshes_compose():
    m = MeshTet().refined(1).with_subdomains({"s": lambda x: x[0] < 0.5})
    r = m.scaled(2.0).refined(1).translated([1.0, 0.0, 0.0])
    assert not r.is_materialized
    ref = m.refined(1)
    assert np.allclose(r.p, 2 * ref.p + np.array([[1.0], [0.0], [0.0]]))
    assert np.array_equal(r.subdomains["s"], ref.subdomains["s"])


@pytest.mark.parametrize("cls", [MeshTri2, MeshQuad2, MeshTet2])
def test_quadratic_meshes_stay_curved(cls):
    if cls is MeshTri2:
        m = MeshTri2.init_circle(1)
    elif cls is MeshTet2:
        m = MeshTet2.init_ball(1)
    else:
        m = cls.from_mesh(MeshQuad().refined(1)).morphed(lambda p: p[0] + 0.1 * np.sin(np.pi * p[1]))
    s = m.scaled(2.0)
    assert np.array_equal(s.doflocs, 2.0 * m.doflocs)
    assert np.array_equal(s.p, 2.0 * m.p)
    t = m.translated(lambda d: np.ones_like(d))
    assert np.array_equal(t.doflocs, m.doflocs + 1.0)
    mo = m.morphed(lambda p: p[1], lambda p: p[0])
    assert np.array_equal(mo.doflocs[0], m.doflocs[1])
    # the area (volume) scales exactly with the curved geometry
    one = BilinearForm(lambda u, v, w: u * v)
    from skfemx import ElementQuad0, ElementTetP0, ElementTriP0
    e = {MeshTri2: ElementTriP0, MeshQuad2: ElementQuad0, MeshTet2: ElementTetP0}[cls]()
    a0 = one.assemble(Basis(m, e)).toarray().sum()
    a1 = one.assemble(Basis(s, e)).toarray().sum()
    assert np.isclose(a1, a0 * 2 ** m.dim(), rtol=1e-12)
    with pytest.raises(NotImplementedError):
        m.smoothed()


def test_smoothed():
    m = MeshTri().refined(2)
    # move one interior vertex, then smooth it back
    i = m.interior_nodes()[0]
    p = m.p.copy()
    p[:, i] += 0.03
    mm = MeshTri(p, m.t)
    s = mm.smoothed()
    assert np.allclose(s.p[:, m.boundary_nodes()], m.p[:, m.boundary_nodes()])
    assert np.linalg.norm(s.p[:, i] - m.p[:, i]) < np.linalg.norm(mm.p[:, i] - m.p[:, i])
    # fixed nodes do not move
    s2 = mm.smoothed(fixed_nodes=[i])
    assert np.array_equal(s2.p[:, i], mm.p[:, i])
    assert np.array_equal(np.sort(m.interior_nodes()), np.setdiff1d(np.arange(m.nvertices), m.boundary_nodes()))


@pytest.mark.parametrize("name", ["MeshLine", "MeshTri", "MeshQuad", "MeshTet", "MeshHex"])
def test_vs_skfem(name):
    sk = pytest.importorskip("skfem")
    import skfemx
    rng = np.random.default_rng(0)
    sm = getattr(sk, name)().refined(2)
    # jiggle the interior so that smoothing does something
    p = sm.p.copy()
    inner = sm.interior_nodes()
    p[:, inner] += 0.02 * rng.standard_normal((p.shape[0], len(inner)))
    sm = type(sm)(p, sm.t, sort_t=False)
    m = getattr(skfemx, name)(sm.p, sm.t)
    d = sm.p.shape[0]
    f = list(np.linspace(0.5, 2.0, d))
    assert np.array_equal(m.scaled(f).p, sm.scaled(f).p)
    assert np.array_equal(m.translated(f).p, sm.translated(f).p)
    funcs = [lambda p: p[0] ** 2 + p[-1]] + [None] * (d - 1)
    assert np.array_equal(m.morphed(*funcs).p, sm.morphed(*funcs).p)
    if name != "MeshLine":  # scikit-fem's smoothed needs two rows of facets
        assert np.allclose(m.smoothed().p, sm.smoothed().p, rtol=0, atol=1e-14)
        fixed = np.arange(0, sm.p.shape[1], 3)
        assert np.allclose(m.smoothed(fixed).p, sm.smoothed(fixed).p, rtol=0, atol=1e-14)


def test_vs_skfem_quadratic():
    sk = pytest.importorskip("skfem")
    import skfemx
    sm = sk.MeshTri2.init_circle(1)
    m = skfemx.MeshTri2(np.asarray(sm.doflocs), np.asarray(sm.dofs.element_dofs))
    funcs = (lambda p: p[0] + p[1] ** 2, None)
    a, b = m.morphed(*funcs), sm.morphed(*funcs)
    # skfemx numbers the edges differently: compare as point sets and by assembly

    def key(x):
        return {tuple(c) for c in np.round(x, 12).T}
    assert key(a.doflocs) == key(b.doflocs)
    lap = lambda u, v, w: dot(grad(u), grad(v))  # noqa: E731
    A = BilinearForm(lap).assemble(Basis(a, ElementTriP2())).toarray()
    from skfem.helpers import dot as sdot, grad as sgrad
    slap = lambda u, v, w: sdot(sgrad(u), sgrad(v))  # noqa: E731
    B = sk.asm(sk.BilinearForm(slap), sk.Basis(b, sk.ElementTriP2())).toarray()
    assert np.isclose(np.trace(A), np.trace(B), rtol=1e-12)
    assert np.allclose(np.sort(np.linalg.eigvalsh(A)), np.sort(np.linalg.eigvalsh(B)), atol=1e-10)
