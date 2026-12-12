"""Named boundaries and subdomains: index sets, predicates, refinement."""

import numpy as np
import pytest

from skfemx import (Basis, ElementHex2, ElementQuad2, ElementTetP2, ElementTriP2,
                    ElementVector, FacetBasis, MeshHex, MeshQuad, MeshTet, MeshTri,
                    BilinearForm, asm)

MESHES = [
    (MeshTri, ElementTriP2),
    (MeshQuad, ElementQuad2),
    (MeshTet, ElementTetP2),
    (MeshHex, ElementHex2),
]


def _base(cls):
    if cls is MeshTri:
        return cls.init_sqsymmetric()
    if cls is MeshQuad:
        return cls.init_tensor(np.linspace(0, 1, 3), np.linspace(0, 1, 4))
    return cls.init_tensor(*(np.linspace(0, 1, 3),) * 3)


def _left(x):
    return np.abs(x[0]) < 1e-12


@pytest.mark.parametrize("cls,elem", MESHES)
def test_index_tags_survive_refinement(cls, elem):
    m = _base(cls)
    dim = m.dim()
    left = m.facets_satisfying(_left, boundaries_only=True)
    thr = 0.34 if cls is MeshQuad else 0.5  # between element layers
    lower = m.elements_satisfying(lambda x: x[1] < thr)
    m = m.with_boundaries({"left": left}).with_subdomains({"lower": lower})
    assert np.array_equal(m.boundaries["left"], np.sort(left))
    for k in (1, 2):
        r = m.refined(k)
        b, s = r.boundaries["left"], r.subdomains["lower"]
        assert len(b) == len(left) * 2 ** ((dim - 1) * k)
        assert len(s) == len(lower) * 2 ** (dim * k)
        # same geometric boundary and subdomain
        mid = r.p[:, r.facets[:, b]].mean(axis=1)
        assert np.all(np.abs(mid[0]) < 1e-12)
        assert np.all(np.isin(b, r.boundary_facets()))
        assert np.array_equal(b, r.facets_satisfying(_left, boundaries_only=True))
        emid = r.p[:, r.t[:, s]].mean(axis=1)
        assert np.all(emid[1] < thr)
        assert len(s) == len(r.elements_satisfying(lambda x: x[1] < thr))


@pytest.mark.parametrize("cls,elem", MESHES)
def test_get_dofs_index_sets_equal_predicates(cls, elem):
    m = _base(cls).refined(1)
    ix = m.facets_satisfying(_left, boundaries_only=True)
    mi = m.with_boundaries({"left": ix})
    mp = m.with_boundaries({"left": _left})
    for e in (elem(), ElementVector(elem())):
        bi, bp = Basis(mi, e), Basis(mp, e)
        assert np.array_equal(bi.get_dofs("left"), bp.get_dofs("left"))
        assert len(bi.get_dofs("left")) > 0
    # FacetBasis on a named index-set boundary
    fb = FacetBasis(mi, elem(), facets="left")
    one = BilinearForm(lambda u, v, w: u * v)
    M = asm(one, fb).toarray()
    assert abs(M.sum() - 1.0) < 1e-10  # side of the unit square/cube


def test_tags_on_lazy_refined_mesh():
    m = MeshTri().refined(2)
    assert not m.is_materialized
    m2 = m.with_subdomains({"a": lambda x: x[0] < 0.5})
    assert not m2.is_materialized
    assert len(m2.subdomains["a"]) == m2.nelements // 2
    m3 = m2.with_subdomains({"b": np.array([0, 1, 2])}).refined(1)
    assert len(m3.subdomains["b"]) == 12
    assert len(m3.subdomains["a"]) == m3.nelements // 2


def test_with_boundaries_rejects_bad_values():
    m = MeshTri()
    with pytest.raises(TypeError):
        m.with_boundaries({"a": np.array([0.5])})
    with pytest.raises(ValueError):
        m.with_boundaries({"a": np.array([1000])}).boundaries


def test_tag_plots_helpers():
    m = MeshTri().refined(2).with_defaults().with_subdomains({"a": lambda x: x[0] < 0.5})
    mesh, y = m.subdomain_tags()
    assert mesh is m and y.max() == 1 and np.sum(y == 1) == m.nelements // 2
    _, yb = m.boundary_tags()
    assert len(yb) == len(m.boundary_facets())
    assert set(np.unique(yb)) == {1, 2, 3, 4}


def test_from_skfem_tags():
    skfem = pytest.importorskip("skfem")
    sm = skfem.MeshTet.init_tensor(*(np.linspace(0, 1, 3),) * 3).with_defaults()
    sm = sm.with_subdomains({"half": lambda x: x[0] < 0.5})
    m = MeshTet.from_skfem(sm)
    assert set(m.boundaries) == set(sm.boundaries)
    for k, v in sm.boundaries.items():
        a = np.sort(np.sort(np.asarray(sm.facets)[:, v], axis=0), axis=1)
        b = np.sort(np.sort(m.facets[:, m.boundaries[k]], axis=0), axis=1)
        assert np.array_equal(np.sort(a.T, axis=0), np.sort(b.T, axis=0))
    assert np.array_equal(m.subdomains["half"], np.sort(sm.subdomains["half"]))
    back = m.to_skfem()
    for k, v in sm.boundaries.items():
        assert np.array_equal(np.sort(back.boundaries[k]), np.sort(v))
