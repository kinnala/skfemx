"""skfemx.cad: programmable CAD on the vendored springrep kernel.

The same tests run in CPython and in Pyodide (scripts/pyodide_test.mjs).
"""

import math
import pickle

import numpy as np
import pytest

from skfemx import _core

if not hasattr(_core, "Brep"):
    pytest.skip("skfemx built without the cad feature", allow_module_level=True)

from skfemx import MeshTri  # noqa: E402
from skfemx.cad import (  # noqa: E402
    XY, XZ, Assembly, CadError, Plane, Profile, Shape, arc, assembly, box, cache_clear, cache_info, circle, cone,
    cylinder, difference, ellipsoid, extrude, intersection, kernel_version, line, loft, polygon, read_step, rect,
    revolve, sphere, spline, torus, union,
)


def plate():
    """springrep's README part: a 60 x 40 x 8 plate, a bore of diameter 12
    through it, the bore's rim on the top face rounded with radius 1.5."""
    p = extrude(rect(60, 40), 8, name="plate")
    bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
    return (p - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")


def plate_volume():
    """The round removes the region between a square corner and a quarter
    circle, swept round the axis (Pappus)."""
    r, R = 1.5, 6.0
    spandrel = r * r * (1 - math.pi / 4)
    centroid = r * (10 - 3 * math.pi) / (3 * (4 - math.pi))
    return 60 * 40 * 8 - math.pi * R**2 * 8 - 2 * math.pi * (R + centroid) * spandrel


def flanged_tube():
    """springrep's flanged-tube example: unions, a fillet, a bore, twelve
    bolt holes and a chamfer."""
    LEN, FL = 56.0, 6.0
    top = LEN - FL
    body = cylinder(32, FL, name="base") + cylinder(14, top - FL, base=(0, 0, FL), name="tube")
    body = body + cylinder(32, FL, base=(0, 0, top), name="top")
    body = body.fillet([("base.end", "tube.side"), ("top.start", "tube.side")], 4, name="root")
    body = body - cylinder(10.5, LEN + 2, base=(0, 0, -1), name="bore")
    holes = [cylinder(3.3, FL + 2, base=(24.5 * math.cos(a), 24.5 * math.sin(a), z), name="bolt")
             for z in (-1, top - 1) for a in np.arange(6) * math.pi / 3]
    body = difference(body, holes)
    return body.chamfer([("base.start", "bore.side"), ("top.end", "bore.side")], 1.5, name="lead")


def test_version():
    version, digest = _core.springrep_version()
    assert kernel_version() == version
    assert version.count(".") == 2 and len(digest) == 16


def test_plate():
    s = plate()
    assert s.volume == pytest.approx(plate_volume(), rel=1e-12)
    assert s.check() == []
    assert s.nsolids == 1 and s.nfaces == 8
    assert s.names() == sorted(["plate.start", "plate.end", "plate.u_min", "plate.u_max", "plate.v_min",
                                "plate.v_max", "bore.side", "round.round_0"])
    assert list(s.faces("plate.v_*")) == [i for i, n in enumerate(s.face_names) if n[0].startswith("plate.v_")]
    assert len(s.faces("bore.side", "round.*")) == 2
    lo, hi = s.bbox
    assert np.allclose(lo, [-30, -20, 0]) and np.allclose(hi, [30, 20, 8])
    assert list(s.contains([(20, 0, 4), (0, 0, 4), (0, 0, 20), (6.5, 0, 4), (5.9, 0, 4)])) == [1, 0, 0, 1, 0]
    assert s.area == pytest.approx(s.face_areas().sum(), rel=1e-12)


def test_flanged_tube():
    s = flanged_tube()
    assert s.check() == []
    assert {"base.start", "bolt.side", "bore.side", "lead.bevel_0", "lead.bevel_1", "root.round_0",
            "root.round_1", "tube.side", "top.end"} <= set(s.names())
    assert len(s.faces("bolt.side")) == 12
    assert np.allclose(s.centroid[:2], 0, atol=1e-9)
    assert s.centroid[2] == pytest.approx(28, rel=1e-9)   # symmetric about z = 28


@pytest.mark.parametrize("shape, exact", [
    (lambda: sphere(2), 4 / 3 * math.pi * 8),
    (lambda: torus(3, 1), 2 * math.pi**2 * 3),
    (lambda: cone(2, 1, 3), math.pi * 3 / 3 * (4 + 2 + 1)),
    (lambda: ellipsoid((1, 2, 3)), 4 / 3 * math.pi * 6),
    (lambda: cylinder(2, 5, base=(1, 2, 3), axis=(1, 1, 0)), math.pi * 4 * 5),
    (lambda: box((2, 3, 4), center=(1, 1, 1)), 24),
    (lambda: extrude(polygon([(0, 0), (10, 0), (10, 5), (0, 5)]) - circle(2, center=(5, 2.5)), 2), 2 * (50 - math.pi)),
    (lambda: revolve(rect(4, 2, center=(8, 1)), name="washer"), math.pi * (10**2 - 6**2) * 2),
    (lambda: revolve(rect(4, 2, center=(8, 1)), 90), math.pi * (10**2 - 6**2) * 2 / 4),
    (lambda: box((20, 10, 5)).shell(1, open="box.end"), 20 * 10 * 5 - 18 * 8 * 4),
    # outward offset of a box: faces, edges as quarter cylinders, corners as ball eighths
    (lambda: box((20, 10, 5)).offset(1), 1000 + 700 + 140 * math.pi / 4 + 4 / 3 * math.pi),
    (lambda: box(2) + box(2, origin=(1, 1, 1)), 15),
    (lambda: box(2) - box(2, origin=(1, 1, 1)), 7),
    (lambda: box(2) & box(2, origin=(1, 1, 1)), 1),
    (lambda: union(box(1), box(1, origin=(2, 0, 0)), box(1, origin=(4, 0, 0))), 3),
])
def test_volumes(shape, exact):
    s = shape()
    assert s.check() == []
    assert s.volume == pytest.approx(exact, rel=1e-9)


def test_profiles():
    # lines and arcs end to end: a slot
    slot = Profile.from_segments([
        line((0, -1), (4, -1), "bottom"), arc((4, 0), 1, -90, 180, "right"),
        line((4, 1), (0, 1), "top"), arc((0, 0), 1, 90, 180, "left"),
    ])
    s = extrude(slot, 1, name="slot")
    assert s.volume == pytest.approx(8 + math.pi, rel=1e-9)
    assert {"slot.bottom", "slot.right", "slot.top", "slot.left"} <= set(s.names())
    # a periodic spline through points of the unit circle encloses about pi
    pts = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, 41)[:-1]]
    assert extrude(spline(pts), 1).volume == pytest.approx(math.pi, rel=1e-5)
    # rect's edge names follow springrep's
    assert {"extrude.v_min", "extrude.u_max", "extrude.v_max", "extrude.u_min"} <= set(extrude(rect(1, 2), 1).names())
    with pytest.raises(ValueError):
        circle()
    with pytest.raises(ValueError):
        polygon([(0, 0), (1, 0)])


def test_planes():
    s = extrude(rect(2, 2), 3, plane=Plane((0, 0, 5), (1, 0, 0), (0, 1, 0)))
    lo, hi = s.bbox
    assert np.allclose(lo, [0, -1, 4]) and np.allclose(hi, [3, 1, 6])
    assert np.allclose(XZ.at(1, 2), [1, 0, 2])
    s = loft([(rect(10, 10), XY), (circle(8), XY.offset(10))], name="l")
    assert s.check() == [] and {"l.start", "l.end"} <= set(s.names())
    assert 10 * math.pi * 16 < s.volume < 10 * 100


def test_transforms():
    b = box((2, 3, 4))
    lo, hi = b.moved((1, 2, 3)).bbox
    assert np.allclose(lo, [1, 2, 3]) and np.allclose(hi, [3, 5, 7])
    lo, hi = b.rotated(90).bbox
    assert np.allclose(lo, [-3, 0, 0], atol=1e-12) and np.allclose(hi, [0, 2, 4], atol=1e-12)
    m = b.mirrored((1, 0, 0))
    assert m.volume == pytest.approx(24) and np.allclose(m.bbox[0], [-2, 0, 0])
    assert b.scaled(2).volume == pytest.approx(24 * 8)
    assert b.moved((1, 0, 0)).names() == b.names()


def test_step_round_trip(tmp_path):
    s = flanged_tube()
    f = tmp_path / "tube.step"
    s.save(str(f))
    r = Shape.load(str(f))
    assert r.volume == pytest.approx(s.volume, rel=1e-9)
    assert r.names() == s.names()
    assert read_step(s.to_step()).nfaces == s.nfaces
    with pytest.raises(ValueError):
        s.save(str(tmp_path / "tube.stl"))


def test_assembly():
    a = assembly(left=box(10, name="a"), right=box(10, origin=(10, 0, 0), name="c"))
    assert isinstance(a, Assembly) and list(a.parts) == ["left", "right"]
    assert len(a.contacts) == 1
    pa, fa, pb, fb = a.contacts[0]
    assert (pa, pb) == ("left", "right")
    assert a["left"].face_names[fa] == ("a.u_max",) and a["right"].face_names[fb] == ("c.u_min",)
    assert a.contact_faces("left") == [fa]
    assert a.volume == pytest.approx(2000)
    # parts that share material are refused
    with pytest.raises(CadError):
        assembly(a=box(10), b=box(10, origin=(5, 0, 0)))
    # a smaller face on a larger one is split
    a = assembly(big=box(10, name="big"), small=box(2, origin=(4, 4, 10), name="small"))
    assert len(a.contacts) == 1
    assert len(a["big"].faces("big.end")) == 2


def test_surface_and_plot():
    s = plate()
    m = s.surface(linear=0.005, angular=5)
    assert isinstance(m, MeshTri) and m.p.shape[0] == 3
    assert set(m.subdomains) == set(s.names())
    assert len(m.face) == m.nelements and set(m.face) == set(range(s.nfaces))
    # watertight: every edge in two triangles, once each way
    t = m.t.T
    e = {tuple(x) for x in np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])}
    assert len(e) == 3 * len(t) and all((b, a) in e for a, b in e)
    # area per face against the exact one
    p = m.p.T
    area = 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    per_face = np.bincount(m.face, weights=area, minlength=s.nfaces)
    assert np.allclose(per_face, s.face_areas(), rtol=2e-3)
    edges = s.edges()
    assert len(edges) == 12 + 1 + 2 and all(pts.shape[1] == 3 and len(f) == 2 for pts, f in edges)
    plot = s.plot()
    assert plot.data.fields == ["face"]
    assert plot.data.meta["labels"]["face"][s.faces("bore.side")[0]] == "bore.side"


def test_cache_and_pickle():
    cache_clear()
    a = plate()
    misses = cache_info()["misses"]
    b = plate()
    assert b is a and cache_info()["misses"] == misses and cache_info()["hits"] >= 2
    c = pickle.loads(pickle.dumps(a))
    assert c.volume == a.volume and c.names() == a.names() and c is not a
    cache_clear()
    assert cache_info() == {"hits": 0, "misses": 0, "size": 0}


def test_errors():
    b = box(2, name="b")
    with pytest.raises(CadError, match="b.nope"):
        b.fillet(("b.nope", "b.end"), 0.1)
    with pytest.raises(CadError):
        b.shell(1, open="b.missing")
    with pytest.raises(CadError):
        extrude(rect(1, 1), 0)
    with pytest.raises(TypeError):
        extrude([(0, 0), (1, 0), (1, 1)], 1)
    with pytest.raises(ValueError):
        b.fillet("b.end", 0.1)
