"""The regular triangulation of crates/delmesh (skfemx._core.regular_triangulation)."""

import numpy as np
import pytest

from skfemx import _core


def volumes(p, t):
    a, b, c, d = (p[t[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6


def corner_volume(corners):
    return abs(volumes(corners, np.array([[0, 1, 2, 3]]))[0])


def triangulate(points, weights=None):
    t, corners, state = _core.regular_triangulation(np.ascontiguousarray(points, dtype=np.float64),
                                                    None if weights is None else np.asarray(weights, float))
    return t, corners, state, np.vstack([points, corners])


def test_random_points_are_delaunay():
    rng = np.random.default_rng(0)
    x = rng.random((300, 3))
    t, corners, state, p = triangulate(x)
    assert (state == 1).all()
    v = volumes(p, t)
    assert (v > 0).all()
    assert v.sum() == pytest.approx(corner_volume(corners), rel=1e-10)
    # empty circumspheres, among the cells of the points themselves
    inner = t[(t < len(x)).all(axis=1)]
    a = p[inner[:, 0]]
    M = 2 * np.stack([p[inner[:, k]] - a for k in (1, 2, 3)], axis=1)
    rhs = np.stack([(p[inner[:, k]] ** 2).sum(1) - (a ** 2).sum(1) for k in (1, 2, 3)], axis=1)
    centre = np.linalg.solve(M, rhs[..., None])[..., 0]
    r2 = ((a - centre) ** 2).sum(1)
    d2 = ((x[None, :, :] - centre[:, None, :]) ** 2).sum(-1)
    assert (d2 >= r2[:, None] * (1 - 1e-9)).all()
    # every edge of scipy's Delaunay triangulation of the interior is ours too
    sp = pytest.importorskip("scipy.spatial")
    ours = {tuple(sorted(e)) for c in inner for e in ((c[i], c[j]) for i in range(4) for j in range(i + 1, 4))}
    theirs = sp.Delaunay(x)
    hull_free = [s for s in theirs.simplices
                 if np.linalg.norm(x[s].mean(0) - 0.5) < 0.25]   # well inside the cube
    for s in hull_free:
        for i in range(4):
            for j in range(i + 1, 4):
                assert tuple(sorted((s[i], s[j]))) in ours


def test_lattice():
    g = np.stack(np.meshgrid(*[np.arange(5.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    t, corners, state, p = triangulate(g)
    assert (state == 1).all()
    inner = t[(t < len(g)).all(axis=1)]
    assert volumes(p, inner).sum() == pytest.approx(64.0, rel=1e-12)   # the grid is filled
    assert (volumes(p, inner) > 0).all()
    # the same triangulation for the points in another order
    perm = np.random.default_rng(1).permutation(len(g))
    t2, *_ = triangulate(g[perm])
    cells = lambda tt, idx: sorted(tuple(sorted(idx[c])) for c in tt if (c < len(g)).all())  # noqa: E731
    assert cells(t, np.arange(len(g))) == cells(t2, perm)


def test_weights_hidden_and_duplicates():
    rng = np.random.default_rng(2)
    x = rng.random((200, 3))
    w = np.zeros(len(x))
    w[0] = 0.05             # a heavy point: hides some neighbours
    far = int(np.argmax(np.linalg.norm(x - x[0], axis=1)))   # out of the heavy point's reach
    x = np.vstack([x, x[5:8], x[far] + 1e-7])
    w = np.concatenate([w, [0.0, 0.0, 0.0, -1e-3]])
    t, corners, state, p = triangulate(x, w)
    for k in range(3):                                  # of two copies, one is a duplicate
        assert sorted([state[5 + k], state[200 + k]])[0] == -1
    assert state[-1] == 0 and state[far] == 1           # light, next to a vertex: hidden
    assert state[0] == 1 and (state[1:200] == 0).sum() > 0
    used = np.unique(t)
    assert set(np.flatnonzero(state == 1)) == set(used[used < len(x)])
    assert volumes(p, t).sum() == pytest.approx(corner_volume(corners), rel=1e-10)


def test_deterministic():
    x = np.random.default_rng(3).random((2000, 3))
    a = triangulate(x)[0]
    b = triangulate(x)[0]
    assert np.array_equal(a, b)
