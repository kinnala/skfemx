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
    XY, CadError, circle, element_sizes, extrude, rect, refine_sizes, sphere, torus,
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


def test_box_is_exact():
    from skfemx.cad import box
    b = box((2, 1, 0.5), name="b")
    m = b.mesh(h=0.15)
    v = volumes(m)
    assert (v > 0).all() and abs(v.sum() - 1.0) < 1e-12
    assert set(m.boundaries) == set(b.names())
    # each face's triangles lie in its plane and cover it exactly
    planes = {"b.start": (2, 0.0), "b.end": (2, 0.5), "b.u_min": (0, 0.0), "b.u_max": (0, 2.0),
              "b.v_min": (1, 0.0), "b.v_max": (1, 1.0)}
    for name, (axis, value) in planes.items():
        f = m.facets[:, m.boundaries[name]]
        assert np.allclose(m.p[axis, f], value, atol=1e-14)
        p = m.p
        area = 0.5 * np.linalg.norm(np.cross(p[:, f[1]] - p[:, f[0]], p[:, f[2]] - p[:, f[0]], axis=0), axis=0).sum()
        assert area == pytest.approx(b.face_areas()[b.faces(name)[0]], rel=1e-12)
    # the twelve edges are paths, their vertices on the edges
    assert len(m.paths) == 12
    e = m.edges[:, m.paths["b.end|b.u_max"]]
    assert np.allclose(m.p[0, e], 2.0) and np.allclose(m.p[2, e], 0.5)
    assert np.isclose(np.abs(m.p[1, e[0]] - m.p[1, e[1]]).sum(), 1.0)


def test_plate_with_a_filleted_bore():
    plate = extrude(rect(60, 40), 8, name="plate")
    bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
    part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")
    m = part.mesh(h=4.0)
    assert set(m.boundaries) == set(part.names())
    assert (volumes(m) > 0).all()
    assert abs(volumes(m).sum() - part.volume) / part.volume < 2e-3
    f = m.facets[:, m.boundaries["plate.end"]]
    assert np.allclose(m.p[2, f], 8.0, atol=1e-12)
    f = np.unique(m.facets[:, m.boundaries["bore.side"]])
    assert np.allclose(np.hypot(m.p[0, f], m.p[1, f]), 6.0, atol=1e-9)
    assert {"bore.side|round.round_0", "plate.end|round.round_0", "bore.side|plate.start"} <= set(m.paths)
    # the round's edges: a circle of radius 7.5 at z = 8, one of radius 6 at z = 6.5
    e = np.unique(m.edges[:, m.paths["plate.end|round.round_0"]])
    assert np.allclose(m.p[2, e], 8.0) and np.allclose(np.hypot(m.p[0, e], m.p[1, e]), 7.5)
    e = np.unique(m.edges[:, m.paths["bore.side|round.round_0"]])
    assert np.allclose(m.p[2, e], 6.5) and np.allclose(np.hypot(m.p[0, e], m.p[1, e]), 6.0)
    # snapping after bisection keeps every boundary vertex on its face
    s = part.snap(m.refined(np.arange(0, m.nelements, 2)))
    f = m.facets[:, m.boundaries["plate.end"]]
    assert np.allclose(s.p[2, s.facets[:, s.boundaries["plate.end"]]], 8.0, atol=1e-12)
    assert (volumes(s) > 0).all()


def test_cylinder_converges_with_sharp_rims():
    from skfemx.cad import cylinder
    cyl = cylinder(1, 2, name="cyl")
    errs = []
    for h in (0.4, 0.2, 0.1):
        m = cyl.mesh(h=h)
        errs.append(abs(volumes(m).sum() - 2 * np.pi) / (2 * np.pi))
        assert set(m.paths) == {"cyl.end|cyl.side", "cyl.side|cyl.start"}
        side = np.unique(m.facets[:, m.boundaries["cyl.side"]])
        assert np.allclose(np.hypot(m.p[0, side], m.p[1, side]), 1.0, atol=1e-9)
        end = np.unique(m.facets[:, m.boundaries["cyl.end"]])
        assert np.allclose(m.p[2, end], 2.0, atol=1e-12)
    assert errs[1] < errs[0] / 2.5 and errs[2] < errs[1] / 2.5, errs


def test_flanged_tube():
    import math
    from skfemx.cad import cylinder, difference
    LEN, FL = 56.0, 6.0
    top = LEN - FL
    body = cylinder(32, FL, name="base") + cylinder(14, top - FL, base=(0, 0, FL), name="tube")
    body = body + cylinder(32, FL, base=(0, 0, top), name="top")
    body = body.fillet([("base.end", "tube.side"), ("top.start", "tube.side")], 4, name="root")
    body = body - cylinder(10.5, LEN + 2, base=(0, 0, -1), name="bore")
    holes = [cylinder(3.3, FL + 2, base=(24.5 * math.cos(a), 24.5 * math.sin(a), z), name="bolt")
             for z in (-1, top - 1) for a in np.arange(6) * math.pi / 3]
    tube = difference(body, holes).chamfer([("base.start", "bore.side"), ("top.end", "bore.side")], 1.5, name="lead")
    m = tube.mesh(h=6.0)
    assert set(m.boundaries) == set(tube.names())
    assert (volumes(m) > 0).all()
    assert abs(volumes(m).sum() - tube.volume) / tube.volume < 0.05
    f = np.unique(m.facets[:, m.boundaries["bolt.side"]])
    r = np.min([np.hypot(m.p[0, f] - 24.5 * math.cos(a), m.p[1, f] - 24.5 * math.sin(a))
                for a in np.arange(6) * math.pi / 3], axis=0)
    assert np.allclose(r, 3.3, atol=1e-9)
    assert m.mesh_stats["bad_topology"] == 0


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

    def near_far(m):
        mid = m.p[:, m.t].mean(axis=1)
        return (np.linalg.norm(mid - x0, axis=0) < 0.4).sum(), (np.linalg.norm(mid + x0, axis=0) < 0.4).sum()

    m = ball.mesh(h=0.3)
    n0, f0 = near_far(m)
    for _ in range(2):
        mid = m.p[:, m.t].mean(axis=1)
        eta = element_sizes(m) ** 1.5 / (0.05 + np.linalg.norm(mid - x0, axis=0))
        m = ball.mesh(h=0.3, size=(m, refine_sizes(m, eta, theta=0.5)))
        assert list(m.boundaries) == ["ball.skin"]
    n2, f2 = near_far(m)
    # about 40x near the point and 2x across the ball here; the meshes differ
    # a little between platforms, so the test asks for a wide margin only
    assert n2 > 10 * n0
    assert n2 / n0 > 5 * f2 / max(f0, 1)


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


# ---- slivers out (M5) ----

def _dihedral_min(m):
    p, t = np.asarray(m.p), np.asarray(m.t)
    out = []
    for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)):
        e = p[:, t[b]] - p[:, t[a]]
        n1 = np.cross(e, p[:, t[c]] - p[:, t[a]], axis=0)
        n2 = np.cross(e, p[:, t[d]] - p[:, t[a]], axis=0)
        cos = (n1 * n2).sum(0) / np.linalg.norm(n1, axis=0) / np.linalg.norm(n2, axis=0)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.concatenate(out).min()


def test_optimisation_removes_slivers():
    ball = sphere(1, name="ball")
    raw = ball.mesh(h=0.15, optimize=0)
    m = ball.mesh(h=0.15)
    assert _dihedral_min(raw) < 5 and _dihedral_min(m) > 25
    assert m.mesh_stats["dihedral"][0] == pytest.approx(_dihedral_min(m))
    assert m.mesh_stats["edge_removals"] > 0 and m.mesh_stats["smoothed"] > 0
    # the boundary is the same: same facets on the sphere, same tags
    assert np.allclose(np.linalg.norm(m.p[:, boundary_vertices(m, "ball.skin")], axis=0), 1.0, atol=1e-9)
    assert len(m.boundaries["ball.skin"]) == len(raw.boundaries["ball.skin"])
    # parts with sharp features: at least 10 degrees, faces still exact
    plate = extrude(rect(60, 40), 8, name="plate")
    bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
    part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")
    m = part.mesh(h=3.0)
    assert _dihedral_min(m) > 10
    assert np.allclose(m.p[2, m.facets[:, m.boundaries["plate.end"]]], 8.0, atol=1e-12)
    f = np.unique(m.facets[:, m.boundaries["bore.side"]])
    assert np.allclose(np.hypot(m.p[0, f], m.p[1, f]), 6.0, atol=1e-9)
    assert (volumes(m) > 0).all()



# ---------------------------------------------------------------------------
# Assemblies (one mesh of several parts) and quadratic meshes
# ---------------------------------------------------------------------------

def _p0(m, values):
    from skfemx import ElementTetP0
    return Basis(m, ElementTetP0()).interpolate(values)


def test_assembly_of_two_layers_is_conformal_and_exact():
    from skfemx.cad import assembly, box
    asm = assembly(low=box((1, 1, 0.5), name="low"), high=box((1, 1, 0.5), origin=(0, 0, 0.5), name="high"))
    m = asm.mesh(h=0.2)
    assert set(m.subdomains) == {"low", "high"}
    assert len(m.subdomains["low"]) + len(m.subdomains["high"]) == m.nelements
    v = volumes(m)
    assert (v > 0).all()
    assert np.isclose(v[m.subdomains["low"]].sum(), 0.5) and np.isclose(v[m.subdomains["high"]].sum(), 0.5)
    # every element on its own side, the interface flat at z = 1/2
    mid = m.p[:, m.t].mean(axis=1)
    assert (mid[2, m.subdomains["low"]] < 0.5).all() and (mid[2, m.subdomains["high"]] > 0.5).all()
    assert np.allclose(m.p[2, boundary_vertices(m, "low|high")], 0.5, atol=1e-14)
    assert {"low/low.start", "high/high.end", "low|high"} <= set(m.boundaries)
    assert m.mesh_stats["non_manifold"] == 0 and m.mesh_stats["bad_topology"] == 0
    # two conductivities in series: piecewise linear, which P1 holds exactly
    k = np.where(np.isin(np.arange(m.nelements), m.subdomains["low"]), 1.0, 10.0)
    basis = Basis(m, ElementTetP1())
    A = BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v))).assemble(basis, k=_p0(m, k))
    top, bottom = basis.get_dofs("high/high.end").flatten(), basis.get_dofs("low/low.start").flatten()
    x = np.zeros(basis.N)
    x[top] = 1.0
    u = solve(*condense(A, x=x, D=np.union1d(top, bottom)))
    q, z = 1 / 0.55, m.p[2]
    assert np.allclose(u, np.where(z < 0.5, q * z, 0.5 * q + (z - 0.5) * q / 10), atol=1e-10)


def test_two_materials_with_a_curved_interface():
    from skfemx import ElementTetP2
    from skfemx.cad import assembly, jacobian_bounds
    R, k1, k2 = 0.5, 1.0, 10.0
    asm = assembly(core=sphere(R, name="core"), shell=sphere(1, name="skin") - sphere(R, name="hole"))
    assert asm.contacts == [("core", 0, "shell", 1)]

    def exact(x, c):  # -div(k grad u) = 1, u = 0 on |x| = 1, flux continuous at |x| = R
        r2 = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
        return (1 - r2) / (6 * k2) + c * (R * R - r2) * (1 / (6 * k1) - 1 / (6 * k2))

    errs = {}
    for order, elem in ((1, ElementTetP1()), (2, ElementTetP2())):
        for h in (0.4, 0.2):
            m = asm.mesh(h=h, order=order)
            core = np.isin(np.arange(m.nelements), m.subdomains["core"]).astype(float)
            r = np.linalg.norm(m.p[:, boundary_vertices(m, "core|shell")], axis=0)
            assert np.allclose(r, R, atol=1e-12)
            if order == 2:
                assert (jacobian_bounds(m)[0] > 0).all() and m.mesh_stats["jacobian_ratio"] > 0.1
            basis = Basis(m, elem)
            A = BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v))).assemble(
                basis, k=_p0(m, np.where(core > 0, k1, k2)))
            b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
            u = solve(*condense(A, b, D=basis.get_dofs("shell/skin.skin")))
            e = Functional(lambda w: (w["u"] - exact(w.x, w.c)) ** 2).assemble(
                basis, u=basis.interpolate(u), c=_p0(m, core))
            errs[order, h] = float(np.sqrt(e))
    # P2 on the exact interface: about h^3.4 here (11x per halving), and far below P1
    assert errs[2, 0.4] / errs[2, 0.2] > 6, errs
    assert errs[2, 0.2] < errs[1, 0.2] / 20, errs


def test_assembly_snap_keeps_the_interface_on_the_cad():
    from skfemx.cad import assembly
    asm = assembly(core=sphere(0.5, name="core"), shell=sphere(1, name="skin") - sphere(0.5, name="hole"))
    m = asm.mesh(h=0.3)
    s = asm.snap(m.refined(np.arange(0, m.nelements, 3)))
    assert (volumes(s) > 0).all()
    assert np.allclose(np.linalg.norm(s.p[:, boundary_vertices(s, "core|shell")], axis=0), 0.5, atol=1e-12)
    assert np.allclose(np.linalg.norm(s.p[:, boundary_vertices(s, "shell/skin.skin")], axis=0), 1.0, atol=1e-12)
    assert set(s.subdomains) == {"core", "shell"}


def test_quadratic_meshes_converge_at_the_p2_rate():
    from skfemx import ElementTetP2, MeshTet2
    ball = sphere(1, name="ball")

    def l2_error(m):  # u = 1 - |x|^2: P2 holds it, so only the geometry errs
        basis = Basis(m, ElementTetP2())
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
        b = LinearForm(lambda v, w: 6.0 * v).assemble(basis)
        u = solve(*condense(A, b, D=basis.get_dofs("ball.skin")))
        e = Functional(lambda w: (w["u"] - (1 - dot(w.x, w.x))) ** 2)
        return float(np.sqrt(e.assemble(basis, u=basis.interpolate(u))))

    curved, straight = [], []
    for h in (0.5, 0.25):
        m = ball.mesh(h=h)
        straight.append(l2_error(MeshTet2.from_mesh(m)))
        q = ball.mesh(h=h, order=2)
        assert isinstance(q, MeshTet2) and q.snap_stats["left"] == 0
        assert np.allclose(np.linalg.norm(q.doflocs[:, boundary_vertices(q, "ball.skin")], axis=0), 1.0)
        curved.append(l2_error(q))
    # straight sides: O(h^2) (3.4x per halving); on the sphere: O(h^3) or better (10.8x)
    assert straight[0] / straight[1] < 5 and curved[0] / curved[1] > 7, (straight, curved)
    assert curved[1] < straight[1] / 50


def test_jacobian_bounds():
    from skfemx import MeshTet2
    from skfemx.cad import cylinder, jacobian_bounds
    m = MeshTet()
    lo, up = jacobian_bounds(m)
    assert np.allclose(lo, 6 * volumes(m)) and np.allclose(up, lo)
    q = MeshTet2.from_mesh(m)
    lo, up = jacobian_bounds(q)
    assert np.allclose(lo, 6 * volumes(m)) and np.allclose(up, lo)   # straight: constant
    # an edge node pushed far through its element: invalid, and the bound says so
    x = np.array(q.doflocs)
    e = q.nvertices + int(q.t2e[0, 0])
    x[:, e] += 3 * (x[:, e] - x[:, q.t[:, 0]].mean(axis=1))
    lo, up = jacobian_bounds(q._transformed(lambda d: x))
    assert lo.min() <= up.min() and up.min() < 0
    # curved meshes of sharp parts: proven valid
    cyl = cylinder(1, 2, name="cyl")
    c = cyl.mesh(h=0.3, order=2)
    assert (jacobian_bounds(c)[0] > 0).all()
    assert np.allclose(np.hypot(*c.doflocs[:2, boundary_vertices(c, "cyl.side")]), 1.0)
    with pytest.raises(ValueError):
        cyl.mesh(h=0.3, order=3)


def test_mesh_report_and_progress():
    from skfemx.cad import assembly, box, dihedral_angles, mesh_report
    calls = []
    # (a size no other test meshes with: a cached result calls no progress)
    m = sphere(1, name="ball").mesh(h=0.31, progress=lambda stage, n: calls.append((stage, n)))
    assert calls[0] == ("protect", 0) and {s for s, _ in calls} == {"protect", "refine", "optimize"}
    r = m.mesh_report
    assert r["elements"] == m.nelements and r["vertices"] == m.nvertices and r["order"] == 1
    assert sum(r["histogram"]["counts"]) == m.nelements and r["histogram"]["edges"][:2] == [0, 5]
    lo, hi = dihedral_angles(m)
    assert np.isclose(r["dihedral"][0], lo.min()) and r["dihedral"][0] >= 25 and 90 < r["dihedral"][1] < 180
    assert (lo <= hi).all() and (lo > 0).all()
    assert r["boundaries"] == {"ball.skin": len(m.boundaries["ball.skin"])}
    assert set(r["seconds"]) == {"protect", "refine", "optimize", "total"} and r["seconds"]["total"] > 0
    assert "smallest dihedral angle per element" in str(r) and "ball.skin" in str(r)
    # a regular tetrahedron: all dihedral angles arccos(1/3)
    t = MeshTet(np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]).T, np.array([[0, 1, 2, 3]]).T)
    lo, hi = dihedral_angles(t)
    assert np.allclose([lo[0], hi[0]], np.degrees(np.arccos(1 / 3)))
    assert mesh_report(t)["histogram"]["counts"][14] == 1
    # quadratic and assembly meshes
    asm = assembly(low=box((1, 1, 0.5), name="low"), high=box((1, 1, 0.5), origin=(0, 0, 0.5), name="high"))
    q = asm.mesh(h=0.3, order=2)
    r = q.mesh_report
    assert r["order"] == 2 and "p2" in r["seconds"] and r["jacobian_ratio"] > 0
    assert r["subdomains"] == {"high": len(q.subdomains["high"]), "low": len(q.subdomains["low"])}
    # an exception from progress stops the meshing
    def stop(stage, n):
        if stage == "refine" and n > 500:
            raise RuntimeError("enough")
    with pytest.raises(RuntimeError, match="enough"):
        sphere(1, name="ball").mesh(h=0.05, progress=stop)
