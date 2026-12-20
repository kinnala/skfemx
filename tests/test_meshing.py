"""Tetrahedral meshes of CAD solids: Shape.mesh (Delaunay refinement, crates/delmesh)."""

import numpy as np
import pytest

from skfemx import _core

if not hasattr(_core, "cad_mesh"):
    pytest.skip("skfemx built without the cad feature", allow_module_level=True)

from skfemx import (  # noqa: E402
    Basis, BilinearForm, ElementTetP1, Functional, LinearForm, MeshTet, condense, dot, grad, solve,
)
from skfemx.cad import (  # noqa: E402
    CadError, element_sizes, extrude, rect, refine_sizes, sphere, torus,
)


def volumes(m):
    p, t = m.p, m.t
    a, b, c, d = (p[:, t[k]] for k in range(4))
    return np.einsum("ij,ij->j", b - a, np.cross(c - a, d - a, axis=0)) / 6


def boundary_vertices(m, name):
    return np.unique(m.facets[:, m.boundaries[name]])


def test_ball():
    ball = sphere(1, name="ball")
    errs = []
    for h in (0.4, 0.2, 0.1):
        m = ball.mesh(h=h)
        assert isinstance(m, MeshTet)
        v = volumes(m)
        assert (v > 0).all()
        errs.append(abs(v.sum() - 4 / 3 * np.pi) / (4 / 3 * np.pi))
        assert list(m.boundaries) == ["ball.skin"]
        # the tagged facets are the whole boundary, and their vertices lie on the sphere
        assert np.array_equal(np.sort(m.boundaries["ball.skin"]), np.sort(m.boundary_facets()))
        r = np.linalg.norm(m.p[:, boundary_vertices(m, "ball.skin")], axis=0)
        assert np.allclose(r, 1.0, atol=1e-9)
        assert m.mesh_stats["non_manifold"] == 0
    # O(h^2): halving h divides the volume error by about four
    assert errs[1] < errs[0] / 2.5 and errs[2] < errs[1] / 2.5, errs


def test_poisson_converges_at_the_p1_rate():
    # -lap u = 1 in the unit ball, u = 0 on the sphere: u = (1 - |x|^2)/6
    errs = []
    for h in (0.4, 0.2, 0.1):
        m = sphere(1, name="ball").mesh(h=h)
        basis = Basis(m, ElementTetP1())
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
        b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
        x = solve(*condense(A, b, D=basis.get_dofs("ball.skin")))
        e = Functional(lambda w: dot(grad(w["u"]) + w.x / 3, grad(w["u"]) + w.x / 3))
        errs.append(np.sqrt(e.assemble(basis, u=basis.interpolate(x))))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert (rates > 0.8).all(), (errs, rates)


def test_torus():
    m = torus(1, 0.4, name="ring").mesh(h=0.1)
    exact = 2 * np.pi ** 2 * 1 * 0.4 ** 2
    assert abs(volumes(m).sum() - exact) / exact < 0.03
    x = m.p[:, boundary_vertices(m, "ring.tube")]
    tube = np.hypot(np.hypot(x[0], x[1]) - 1, x[2])
    assert np.allclose(tube, 0.4, atol=1e-9)
    # genus one: V - E + F = 0 on the boundary
    f = m.facets[:, m.boundaries["ring.tube"]].T
    edges = {tuple(sorted(e)) for tri in f for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))}
    assert len(np.unique(f)) - len(edges) + len(f) == 0


def test_sharp_edges_are_meshed_with_every_face_tagged():
    # features are not protected yet (M4): the edges are rounded, but every face is tagged
    plate = extrude(rect(6, 4), 1, name="plate")
    m = plate.mesh(h=0.3)
    assert set(m.boundaries) == set(plate.names())
    assert 0.9 * 24 < volumes(m).sum() <= 24 + 1e-9
    assert (volumes(m) > 0).all()


def test_sizes():
    ball = sphere(1, name="ball")
    # a callable: finer where x > 0
    m = ball.mesh(h=0.4, size=lambda x: np.where(x[0] > 0, 0.12, 0.4))
    mid = m.p[:, m.t].mean(axis=1)
    assert (mid[0] > 0.3).sum() > 4 * (mid[0] < -0.3).sum()
    # sizes per element of an earlier mesh reproduce it
    m0 = ball.mesh(h=0.15)
    m1 = ball.mesh(h=1.0, size=(m0, element_sizes(m0)))
    assert 0.8 < m1.nelements / m0.nelements < 1.25
    with pytest.raises(ValueError):
        ball.mesh(h=0.4, size=(m0, np.ones(3)))
    with pytest.raises(CadError):
        ball.mesh(h=-1)
    with pytest.raises(CadError):
        ball.mesh(h=0.05, max_vertices=500)


def test_refine_sizes_marks_the_doerfler_set():
    m = sphere(1, name="ball").mesh(h=0.3)
    eta = np.zeros(m.nelements)
    eta[:5] = [5, 4, 3, 2, 1]   # sum of squares 55; the two largest hold 41/55 = 75 %
    h = element_sizes(m)
    out = refine_sizes(m, eta, theta=0.7, factor=0.5)
    assert np.allclose(out[:2], 0.5 * h[:2]) and np.allclose(out[2:], h[2:])
    out = refine_sizes(m, eta, theta=0.9, factor=0.5, coarsen=0.01)
    assert np.allclose(out[:3], 0.5 * h[:3])
    assert np.allclose(out[5:], 2 * h[5:])


def test_adaptive_loop_refines_where_the_indicator_is_large():
    ball = sphere(1, name="ball")
    x0 = np.array([[0.5], [0.5], [0.0]])
    m = ball.mesh(h=0.3)
    counts = []
    for _ in range(2):
        mid = m.p[:, m.t].mean(axis=1)
        eta = element_sizes(m) ** 1.5 / (0.05 + np.linalg.norm(mid - x0, axis=0))
        m = ball.mesh(h=0.3, size=(m, refine_sizes(m, eta, theta=0.5)))
        mid = m.p[:, m.t].mean(axis=1)
        near = np.linalg.norm(mid - x0, axis=0) < 0.25
        far = np.linalg.norm(mid + x0, axis=0) < 0.25
        counts.append((near.sum(), far.sum()))
        assert list(m.boundaries) == ["ball.skin"]
    (n0, f0), (n1, f1) = counts
    assert n1 > 3 * n0 and n1 > 10 * max(f1, 1)
    assert f1 < 3 * max(f0, 1)


def test_deterministic():
    a = sphere(1, name="ball").mesh(h=0.25)
    b = sphere(1, name="ball").mesh(h=0.25, facet_angle=25.000000001)  # not the cached result
    assert np.array_equal(a.t, b.t) and np.array_equal(a.p, b.p)


# ---- refinement that keeps to the geometry: shape.snap(m.refined(...)) (M3b) ----

def test_snap_after_bisection_keeps_the_boundary_on_the_sphere():
    from skfemx.cad import _tet_volumes
    ball = sphere(1, name="ball")
    m = ball.mesh(h=0.3)
    r = m.refined(np.arange(0, m.nelements, 3))
    s = ball.snap(r)
    bv = np.unique(s.facets[:, s.boundaries["ball.skin"]])
    assert np.allclose(np.linalg.norm(s.p[:, bv], axis=0), 1.0, atol=1e-12)
    assert np.linalg.norm(r.p[:, bv], axis=0).min() < 0.99          # straight midpoints were inside
    assert s.snap_stats["left"] == 0 and s.snap_stats["nodes"] == len(bv)
    v = _tet_volumes(np.asarray(s.p), np.asarray(s.t))
    assert (v > 0).all()
    exact = 4 / 3 * np.pi
    assert abs(v.sum() - exact) < abs(_tet_volumes(np.asarray(r.p), np.asarray(r.t)).sum() - exact)
    # nested: the coarse vertices are where they were, the topology is the refined one
    assert np.allclose(s.p[:, :m.nvertices], m.p, atol=1e-12)
    assert np.array_equal(s.t, r.t) and list(s.boundaries) == ["ball.skin"]


def test_snapped_p2_geometry_is_high_order():
    from skfemx import MeshTet2, ElementTetP2
    ball = sphere(1, name="ball")
    exact = 4 / 3 * np.pi
    errs = []
    for h in (0.4, 0.2):
        q = ball.snap(MeshTet2.from_mesh(ball.mesh(h=h)))
        vol = Functional(lambda w: 1.0 + 0 * w.x[0]).assemble(Basis(q, ElementTetP2()))
        errs.append(abs(vol - exact) / exact)
    assert errs[0] < 5e-3 and errs[0] / errs[1] > 8, errs   # straight sides: 1e-1, 2.5e-2
    # Poisson with a quadratic solution: only the boundary's approximation errs
    def h1_error(m):
        basis = Basis(m, ElementTetP2())
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
        b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
        x = solve(*condense(A, b, D=basis.get_dofs("ball.skin")))
        e = Functional(lambda w: dot(grad(w["u"]) + w.x / 3, grad(w["u"]) + w.x / 3))
        return np.sqrt(e.assemble(basis, u=basis.interpolate(x)))
    m = ball.mesh(h=0.3)
    straight, snapped = h1_error(MeshTet2.from_mesh(m)), h1_error(ball.snap(MeshTet2.from_mesh(m)))
    assert snapped < straight / 5, (straight, snapped)


def test_snap_puts_rim_nodes_on_cad_edges():
    from skfemx.cad import _tet_volumes, cylinder
    cyl = cylinder(1, 2, name="cyl")
    s = cyl.snap(cyl.mesh(h=0.25))
    end = np.unique(s.facets[:, s.boundaries["cyl.end"]])
    side = np.unique(s.facets[:, s.boundaries["cyl.side"]])
    rim = np.intersect1d(end, side)
    assert len(rim) > 8
    # every node is on its face or edge, but those the guard held back (the
    # meshes differ slightly between platforms, and so do such moves)
    held = s.snap_stats["shortened"] + s.snap_stats["left"]
    off_end = np.abs(s.p[2, end] - 2.0) > 1e-12
    off_rim = (np.abs(np.hypot(s.p[0, rim], s.p[1, rim]) - 1.0) > 1e-12) | (np.abs(s.p[2, rim] - 2.0) > 1e-12)
    assert off_end.sum() + off_rim.sum() <= 2 * held
    assert off_end.mean() < 0.05 and off_rim.mean() < 0.2
    # bisection and snapping, again and again: valid and on the geometry
    for _ in range(2):
        mid = s.p[:, s.t].mean(axis=1)
        s = cyl.snap(s.refined(np.flatnonzero(mid[2] > 1.5)), smooth=2)
        assert (_tet_volumes(np.asarray(s.p), np.asarray(s.t)) > 0).all()
        side = np.unique(s.facets[:, s.boundaries["cyl.side"]])
        off = np.abs(np.hypot(s.p[0, side], s.p[1, side]) - 1.0) > 1e-12
        # a move that would invert an element is shortened: those nodes alone stay off
        assert off.sum() <= s.snap_stats["shortened"] + s.snap_stats["left"]
        assert off.mean() < 0.02
    with pytest.raises(ValueError):
        from skfemx import MeshTet2
        cyl.snap(MeshTet2.from_mesh(cyl.mesh(h=0.5)), smooth=1)
