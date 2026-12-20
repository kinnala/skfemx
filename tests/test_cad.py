"""The vendored springrep kernel, linked into skfemx._core (Cargo feature cad).

The same tests run in CPython and in Pyodide (scripts/pyodide_test.mjs).
"""

import math

import numpy as np
import pytest

from skfemx import _core

if not hasattr(_core, "cad_smoke"):
    pytest.skip("skfemx built without the cad feature", allow_module_level=True)


def plate_volume():
    """Plate 60 x 40 x 8, bore of radius 6 through it, the rim on one side
    rounded with radius r = 1.5: the round removes the region between a square
    corner and a quarter circle, swept round the axis (Pappus)."""
    r, R = 1.5, 6.0
    spandrel = r * r * (1 - math.pi / 4)
    centroid = r * (10 - 3 * math.pi) / (3 * (4 - math.pi))  # from the corner
    return 60 * 40 * 8 - math.pi * R**2 * 8 - 2 * math.pi * (R + centroid) * spandrel


def test_version():
    version, source = _core.springrep_version()
    assert version.count(".") == 2 and version[0].isdigit()
    assert len(source) == 16


def test_plate_with_filleted_bore():
    pts = [(20.0, 0.0, 4.0), (0.0, 0.0, 4.0), (0.0, 0.0, 20.0), (6.5, 0.0, 4.0), (5.9, 0.0, 4.0)]
    d = _core.cad_smoke(pts)
    assert d["volume"] == pytest.approx(plate_volume(), rel=1e-12)
    assert d["area"] > 0
    assert list(d["inside"]) == [1, 0, 0, 1, 0]
    names = sorted(n for ns in d["names"] for n in ns)
    assert names == sorted(
        ["plate.start", "plate.end", "plate.u_min", "plate.u_max", "plate.v_min", "plate.v_max", "bore.side", "round.round_0"]
    )


def test_tessellation_is_watertight():
    d = _core.cad_smoke([], linear=0.02)
    p, t, f = d["positions"], d["triangles"], d["face"]
    assert p.shape[1] == 3 and t.shape[1] == 3 and len(f) == len(t)
    assert set(f) == set(range(len(d["names"])))
    # every edge is used twice, once in each direction
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    fwd = {tuple(x) for x in e}
    assert len(fwd) == len(e)
    assert all((b, a) in fwd for a, b in fwd)
    # the enclosed volume (divergence theorem) is close to the exact one
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    assert vol == pytest.approx(plate_volume(), rel=1e-3)
