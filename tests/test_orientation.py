"""Orientation codes of edges and facets, and the global orientation of
facets (preparation for H(div)/H(curl) elements)."""

import itertools

import numpy as np
import pytest

import skfemx as F

REF = {
    "tri": [[0, 1], [1, 2], [0, 2]],
    "quad": [[0, 1], [1, 2], [2, 3], [0, 3]],
    "tet": [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
    "hex": [[0, 1, 4, 2], [0, 2, 6, 3], [0, 3, 5, 1], [2, 4, 7, 6], [1, 5, 7, 4], [3, 6, 7, 5]],
}
EDGES = {
    "tet": [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]],
    "hex": [[0, 1], [0, 2], [0, 3], [1, 4], [1, 5], [2, 4], [2, 6], [3, 5], [3, 6], [4, 7], [5, 7], [6, 7]],
}


def _states(n):
    """scikit-fem's element_transforms._states."""
    if n == 4:
        return [tuple((k0 + d * m) % 4 for m in range(4)) for k0 in range(4) for d in (1, -1)]
    return list(itertools.permutations(range(n)))


def _global_state(g):
    """scikit-fem's element_transforms._global_state (one entity)."""
    g = np.asarray(g)
    if len(g) == 4:
        k0 = int(np.argmin(g))
        d = 1 if g[(k0 + 1) % 4] < g[(k0 - 1) % 4] else -1
        return tuple((k0 + d * m) % 4 for m in range(4))
    return tuple(int(i) for i in np.argsort(g))


def _shuffled(m, seed):
    """The mesh with its vertices renumbered randomly (unsorted connectivity)."""
    perm = np.random.default_rng(seed).permutation(m.nvertices)
    inv = np.argsort(perm)
    return type(m)(m.p[:, perm], inv[m.t])


MESHES = [
    _shuffled(F.MeshTri().refined(2), 0),
    _shuffled(F.MeshQuad().refined(2), 1),
    _shuffled(F.MeshTet().refined(1), 2),
    _shuffled(F.MeshHex().refined(1), 3),
]


@pytest.mark.parametrize("m", MESHES)
def test_codes_follow_skfem_convention(m):
    t = m.t
    codes = m.t2f_orient
    for lf, fv in enumerate(REF[m._kind]):
        states = _states(len(fv))
        for e in range(m.nelements):
            assert states[codes[lf, e]] == _global_state(t[fv, e])
    if m.dim() == 3:
        ce = m.t2e_orient
        for le, (a, b) in enumerate(EDGES[m._kind]):
            assert np.array_equal(ce[le], (t[a] > t[b]).astype(np.uint8))


@pytest.mark.parametrize("m", MESHES)
def test_codes_match_skfem_helpers(m):
    """The same states as scikit-fem's own helpers, on an unsorted mesh."""
    et = pytest.importorskip("skfem.element.element_transforms")
    t = m.t
    for lf, fv in enumerate(REF[m._kind]):
        g = t[fv]
        states = _states(len(fv))
        if len(fv) == 4:
            ref = et._global_state(g).T
        else:
            ref = np.argsort(g, axis=0).T
        assert [states[c] for c in m.t2f_orient[lf]] == [tuple(int(x) for x in r) for r in ref]
        assert et._states(len(fv)) == states


def _entity_normal(p, verts):
    """scikit-fem's entity_normal for physical points (vertices in order)."""
    x = p[:, verts]
    if len(verts) == 2:
        d = x[:, 1] - x[:, 0]
        return np.array([d[1], -d[0]])
    if len(verts) == 4:
        return np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 0])
    return np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])


@pytest.mark.parametrize("m", MESHES + [_shuffled(F.MeshLine1(np.linspace(0, 1, 7)), 4)])
def test_global_facet_orientation(m):
    """Both sides of an interior facet have the same points, normal (outward
    from f2t[0], as in scikit-fem) and sign; sign * n equals the normal of
    the facet's vertices in increasing global order."""
    interior = np.nonzero(m.f2t[1] >= 0)[0]
    E = {"line": F.ElementLineP1, "tri": F.ElementTriP1, "quad": F.ElementQuad1, "tet": F.ElementTetP1,
         "hex": F.ElementHex1}[m._kind]
    fb0 = F.FacetBasis(m, E(), facets=interior)
    fb1 = F.FacetBasis(m, E(), facets=interior, side=1)
    n0, n1 = fb0.normals, fb1.normals
    s0, s1 = fb0.facet_orientation(), fb1.facet_orientation()
    assert np.allclose(np.asarray(fb0.global_coordinates()), np.asarray(fb1.global_coordinates()), rtol=0,
                       atol=1e-14)
    assert np.allclose(n0, n1, rtol=0, atol=1e-14)
    assert np.array_equal(s0, s1)
    g0 = n0 * s0[None]
    assert np.allclose(g0, n1 * s1[None])
    if m.dim() > 1:
        # scikit-fem's global normal: entity_normal of the sorted vertices
        verts = m.facets[:, interior]
        for k, f in enumerate(interior):
            v = np.sort(verts[:, k])
            if len(v) == 4:
                # the cyclic order of the quadrilateral from its smallest vertex
                cyc = None
                for lf, e in ((lf, m.f2t[0, f]) for lf in range(6)):
                    if m.t2f[lf, e] == f:
                        loc = m.t[REF[m._kind][lf], e]
                        st = _global_state(loc)
                        cyc = loc[list(st)]
                v = cyc
            ng = _entity_normal(m.p, v)
            assert np.allclose(g0[:, k, 0] * np.linalg.norm(ng), ng, atol=1e-12)
    else:
        # points: the direction of increasing coordinate
        assert np.allclose(g0, 1.0)


def test_side_one_requires_interior_facets():
    m = F.MeshTri().refined(1)
    with pytest.raises(ValueError, match="side"):
        F.FacetBasis(m, F.ElementTriP1(), side=1).N


def test_orientation_codes_are_lazy():
    m = F.MeshTet().refined(1)
    assert not m.is_materialized
    assert m.t2e_orient.shape == (6, m.nelements)
