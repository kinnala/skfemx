"""Write the fixtures of step::tests::a_face_that_stops_where_its_spline_crosses_itself_is_read.

Each is a wedge under the polynomial surface

    S(u, v) = (u v, u, v^2),

written entity by entity from the ISO 10303-42 definitions. S passes through itself along the z
axis: S(0, v) = S(0, -v) = (0, 0, v^2), and the two sheets part from the origin, where the rate
of S in v vanishes and its map drops rank (the pinch point of Whitney's umbrella; H. Whitney,
"The general type of singularity of a set of 2n - 1 smooth functions of n variables", Duke
Mathematical Journal 10, 1943). S is a B-spline surface of degree 1 in u and 2 in v with one
span, its control points in closed form.

The wedge's curved face is S over 0 <= u <= A, -B <= v <= B. Its boundary runs down the z axis
from (0, 0, B^2) to the origin on the sheet v > 0 and up again on the sheet v < 0: the face uses
that edge twice, at two images that meet only at the origin. The wedge is closed by the plane
z = B^2, a triangle, and the plane y = A, the segment of the parabola z = x^2 / A^2 under
z = B^2. At height z its section is the triangle with corners (0, 0) and (+-A sqrt z, A), of area
A^2 sqrt z, so its volume is

    int_0^(B^2) A^2 sqrt z dz = (2 / 3) A^2 B^3,

256 / 3 for A = 4, B = 2. The triangle's area is A^2 B = 32 and the parabola's segment's
(4 / 3) A B^3 = 128 / 3.

- pinch-wedge.step: S is written over -2 <= u <= 4, so the axis lies inside its domain, each
  point of it at two parameters four apart at the top.
- pinch-wedge-side.step: S is written over 0 <= u <= 4, the axis a side of its domain.
- pinch-wedge-turned.step: as the first, S written with v reversed, w = -v.

The Python standard library only; run with

    python3 src/step/fixtures/pinch-fixtures.py

to write them beside this script. It takes its writer from band-fixtures.py, beside it.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # no compiled copy of the writer beside the fixtures
_spec = importlib.util.spec_from_file_location("band_fixtures", HERE / "band-fixtures.py")
band = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(band)
real = band.real

A, B = 4.0, 2.0


def surface(s, u0, u1, turned):
    """S over [u0, u1] x [-B, B] as one Bezier patch: x = u v and y = u are linear in each
    parameter, and z = v^2 has the Bezier coefficients B^2, -B^2, B^2 over [-B, B]."""
    sign = -1.0 if turned else 1.0
    rows = []
    for u in (u0, u1):
        row = [s.point((sign * u * v, u, z)) for v, z in ((-B, B * B), (0.0, -B * B), (B, B * B))]
        rows.append("(%s)" % ",".join(f"#{p}" for p in row))
    return s.add(
        "B_SPLINE_SURFACE_WITH_KNOTS('',1,2,(%s),.UNSPECIFIED.,.F.,.F.,.F.,(2,2),(3,3),"
        "(%s,%s),(%s,%s),.UNSPECIFIED.)" % (",".join(rows), real(u0), real(u1), real(-B), real(B))
    )


def parabola(s):
    """S(A, v) for v from -B to B: a quadratic Bezier."""
    ids = ",".join(f"#{s.point(p)}" for p in ((-A * B, A, B * B), (0.0, A, -B * B), (A * B, A, B * B)))
    return s.add(
        f"B_SPLINE_CURVE_WITH_KNOTS('',2,({ids}),.UNSPECIFIED.,.F.,.F.,(3,3),"
        f"({real(-B)},{real(B)}),.UNSPECIFIED.)"
    )


def wedge(name, u0, turned=False):
    s = band.Step()
    tip = s.vertex((0.0, 0.0, 0.0))
    top = s.vertex((0.0, 0.0, B * B))
    low = s.vertex((-A * B, A, B * B))
    high = s.vertex((A * B, A, B * B))
    axis = s.edge(tip, top, s.line(tip[1], top[1]))
    out_low = s.edge(top, low, s.line(top[1], low[1]))
    out_high = s.edge(top, high, s.line(top[1], high[1]))
    arc = s.edge(low, high, parabola(s))
    chord = s.edge(high, low, s.line(high[1], low[1]))
    # Round S's normal S_u x S_v = (2 v, -2 v^2, -u), which points out of the wedge: along
    # v = -B, along u = A, back along v = B, then down the axis on one sheet and up it on the
    # other. Written with v reversed, the normal points in, and the face is flagged so.
    curved = s.face(
        surface(s, u0, A, turned),
        not turned,
        [(True, [(out_low, True), (arc, True), (out_high, False), (axis, False), (axis, True)])],
    )
    lid = s.face(
        s.plane((0.0, 0.0, B * B), (0, 0, 1)),
        True,
        [(True, [(out_high, True), (chord, True), (out_low, False)])],
    )
    side = s.face(
        s.plane((0.0, A, 0.0), (0, 1, 0), (0, 0, 1)),
        True,
        [(True, [(chord, False), (arc, False)])],
    )
    return s.text([curved, lid, side], name.replace("-", "_"))


def main():
    here = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    fixtures = {
        "pinch-wedge": wedge("pinch-wedge", -2.0),
        "pinch-wedge-side": wedge("pinch-wedge-side", 0.0),
        "pinch-wedge-turned": wedge("pinch-wedge-turned", -2.0, turned=True),
    }
    for name, text in fixtures.items():
        (here / f"{name}.step").write_text(text)


if __name__ == "__main__":
    main()
