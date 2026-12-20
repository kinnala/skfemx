"""Programmable CAD on the springrep B-rep kernel.

Solids are exact boundary representations: planes, cylinders, cones,
spheres, tori, swept and spline surfaces. Every operation returns a new,
valid :class:`Shape` or raises :class:`CadError`. Each face carries the names
of the operations that made it, ``"feature.face"``: a sweep names its caps
``start`` and ``end`` and each side after its profile edge; a fillet names
its rounds ``"<name>.round_<i>"``. Later operations pick faces and edges by
these names, and meshes made from a shape tag their boundaries with them.

>>> from skfemx.cad import *
>>> plate = extrude(rect(60, 40), 8, name="plate")
>>> bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
>>> part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")
>>> round(part.volume, 4)
18276.0016
>>> part.names()[:3]
['bore.side', 'plate.end', 'plate.start']

Lengths are in model units (the kernel's tolerances suit parts measured in
millimetres to metres); angles are in degrees. Results are cached: building
the same shape again with the same arguments returns the cached result,
which makes re-running a script cheap (see :func:`cache_clear`).
"""

from __future__ import annotations

import collections
import fnmatch
import math
import os
from typing import Iterable, Sequence

import numpy as np

from .. import _core

if not hasattr(_core, "Brep"):  # pragma: no cover
    raise ImportError("skfemx was built without the 'cad' feature")

CadError = _core.CadError
CadError.__module__ = __name__

__all__ = [
    "CadError", "Plane", "XY", "YZ", "XZ", "Profile", "line", "arc", "rect", "circle", "polygon", "spline",
    "Shape", "extrude", "revolve", "loft", "box", "cylinder", "sphere", "cone", "torus", "ellipsoid",
    "union", "difference", "intersection", "Assembly", "assembly", "read_step", "cache_clear", "cache_info",
    "kernel_version", "refine_sizes", "element_sizes",
]


def kernel_version():
    """The springrep version vendored into this build of skfemx."""
    return _core.springrep_version()[0]


# --------------------------------------------------------------------------
# Caching
# --------------------------------------------------------------------------

_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_CACHE_SIZE = 256
_STATS = {"hits": 0, "misses": 0}


def cache_clear():
    """Forget the cached results of CAD operations."""
    _CACHE.clear()
    _STATS.update(hits=0, misses=0)


def cache_info():
    """``{'hits': ..., 'misses': ..., 'size': ...}``."""
    return dict(_STATS, size=len(_CACHE))


def _key(x):
    if isinstance(x, Shape):
        return ("shape", x._digest())
    if isinstance(x, (Profile, Plane)):
        return (type(x).__name__, x._key)
    if isinstance(x, (list, tuple)):
        return tuple(_key(y) for y in x)
    if isinstance(x, dict):
        return tuple(sorted((k, _key(v)) for k, v in x.items()))
    if isinstance(x, np.ndarray):
        return ("array", x.shape, x.tobytes())
    if isinstance(x, float):
        return float(x)
    return x


def _cached(op, *args):
    """``_core.<op>(*args)``, cached on the arguments' contents."""
    key = (op, _key(args))
    hit = _CACHE.get(key)
    if hit is not None:
        _CACHE.move_to_end(key)
        _STATS["hits"] += 1
        return hit
    _STATS["misses"] += 1
    core_args = [a._b if isinstance(a, Shape) else a for a in args]
    core_args = [[s._b for s in a] if isinstance(a, list) and a and isinstance(a[0], Shape) else a
                 for a in core_args]
    out = getattr(_core, op)(*core_args)
    out = Shape(out) if isinstance(out, _core.Brep) else out
    _CACHE[key] = out
    if len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return out


# --------------------------------------------------------------------------
# Planes
# --------------------------------------------------------------------------

def _vec(v, n=3):
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError("expected %d finite numbers, got %r" % (n, v))
    return a


def _perpendicular(z):
    z = z / np.linalg.norm(z)
    a = np.eye(3)[np.argmin(np.abs(z))]
    x = a - np.dot(a, z) * z
    return x / np.linalg.norm(x)


class Plane:
    """A sketch plane: an origin, a normal (the sweep direction) and the
    direction of the sketch's ``u`` axis; ``v`` is ``normal × xdir``."""

    __slots__ = ("origin", "normal", "xdir", "_key")

    def __init__(self, origin=(0, 0, 0), normal=(0, 0, 1), xdir=None):
        o, z = _vec(origin), _vec(normal)
        if np.linalg.norm(z) == 0:
            raise ValueError("a plane needs a nonzero normal")
        z = z / np.linalg.norm(z)
        x = _perpendicular(z) if xdir is None else _vec(xdir)
        x = x - np.dot(x, z) * z
        if np.linalg.norm(x) < 1e-12:
            raise ValueError("xdir must not be parallel to the normal")
        x = x / np.linalg.norm(x)
        self.origin, self.normal, self.xdir = o, z, x
        self._key = tuple(o) + tuple(z) + tuple(x)

    @property
    def ydir(self):
        return np.cross(self.normal, self.xdir)

    def offset(self, distance):
        """The plane moved by ``distance`` along its normal."""
        return Plane(self.origin + distance * self.normal, self.normal, self.xdir)

    def moved(self, by):
        """The plane translated by ``by``."""
        return Plane(self.origin + _vec(by), self.normal, self.xdir)

    def at(self, u, v):
        """The point ``(u, v)`` of the plane, in space."""
        return self.origin + u * self.xdir + v * self.ydir

    def _frame(self):
        return (tuple(self.origin), tuple(self.normal), tuple(self.xdir))

    def __repr__(self):
        f = lambda a: "(%s)" % ", ".join("%g" % c for c in a)  # noqa: E731
        return "Plane(origin=%s, normal=%s, xdir=%s)" % (f(self.origin), f(self.normal), f(self.xdir))


XY = Plane((0, 0, 0), (0, 0, 1), (1, 0, 0))
"""The xy plane, sweeping along +z (u = x, v = y)."""
YZ = Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))
"""The yz plane, sweeping along +x (u = y, v = z)."""
XZ = Plane((0, 0, 0), (0, -1, 0), (1, 0, 0))
"""The xz plane, sweeping along -y (u = x, v = z): profiles for revolving about z."""


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------

def _seg(kind, nums, name):
    return (kind, tuple(float(v) for v in nums), str(name))


def line(a, b, name="line"):
    """A straight profile edge from ``a`` to ``b``, for :meth:`Profile.from_segments`."""
    return _seg("line", (*_vec(a, 2), *_vec(b, 2)), name)


def arc(center, radius, start, sweep, name="arc"):
    """An arc about ``center`` from angle ``start`` through ``sweep``
    (degrees, counter-clockwise when positive)."""
    return _seg("arc", (*_vec(center, 2), radius, math.radians(start), math.radians(sweep)), name)


class Profile:
    """A planar region for sweeping: an outline and any number of holes.
    Each edge has a name, which the faces swept from it carry. ``a - b``
    adds ``b``'s outline to ``a`` as a hole."""

    __slots__ = ("loops", "_key")

    def __init__(self, loops):
        self.loops = tuple(tuple(_seg(*s) for s in loop) for loop in loops)
        if not self.loops or not all(self.loops):
            raise ValueError("a profile needs a non-empty outline")
        self._key = self.loops

    @classmethod
    def from_segments(cls, segments):
        """One loop of :func:`line` and :func:`arc` segments, end to end."""
        return cls([list(segments)])

    def __sub__(self, other):
        if not isinstance(other, Profile):
            return NotImplemented
        return Profile(self.loops + other.loops[:1])

    def with_holes(self, *holes):
        """The profile with the outlines of ``holes`` cut out."""
        return Profile(self.loops + tuple(h.loops[0] for h in holes))

    def __repr__(self):
        return "<Profile: %d loop(s), edges %s>" % (
            len(self.loops), sorted({s[2] for loop in self.loops for s in loop}))


def rect(width, height, center=(0, 0)):
    """A ``width × height`` rectangle; its edges are ``v_min`` (bottom),
    ``u_max`` (right), ``v_max`` (top) and ``u_min`` (left)."""
    cx, cy = _vec(center, 2)
    w, h = width / 2, height / 2
    p = [(cx - w, cy - h), (cx + w, cy - h), (cx + w, cy + h), (cx - w, cy + h)]
    names = ["v_min", "u_max", "v_max", "u_min"]
    return Profile([[line(p[i], p[(i + 1) % 4], names[i]) for i in range(4)]])


def circle(diameter=None, center=(0, 0), radius=None, name="side"):
    """A circle of the given diameter (or ``radius=``); its edge is ``name``."""
    if (diameter is None) == (radius is None):
        raise ValueError("give either the diameter or radius=")
    r = radius if radius is not None else diameter / 2
    return Profile([[_seg("circle", (*_vec(center, 2), r), name)]])


def polygon(points, names=None):
    """A closed polygon; edge ``i`` runs from point ``i`` to point ``i+1``
    and is named ``names[i]`` (default ``e0``, ``e1``, …)."""
    p = [tuple(_vec(q, 2)) for q in points]
    if len(p) < 3:
        raise ValueError("a polygon needs at least three points")
    names = names or ["e%d" % i for i in range(len(p))]
    if len(names) != len(p):
        raise ValueError("one name per edge")
    return Profile([[line(p[i], p[(i + 1) % len(p)], names[i]) for i in range(len(p))]])


def spline(points, name="side", corners=None):
    """A closed outline through ``points``: one periodic C² cubic, or with
    ``corners=angle`` (degrees) a corner wherever the outline turns by
    more than ``angle``, straight edges through collinear runs and splines
    between."""
    flat = [c for q in points for c in _vec(q, 2)]
    if corners is None:
        return Profile([[_seg("spline", flat, name)]])
    return Profile([[_seg("smooth", flat + [math.radians(corners)], name)]])


def _loops(profile):
    if not isinstance(profile, Profile):
        raise TypeError("expected a Profile (rect, circle, polygon, spline, Profile.from_segments)")
    return [list(loop) for loop in profile.loops]


# --------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------

def _rotation(axis, angle):
    k = _vec(axis)
    k = k / np.linalg.norm(k)
    a = math.radians(angle)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _pairs(edges):
    if isinstance(edges, tuple) and len(edges) == 2 and all(isinstance(e, str) for e in edges):
        edges = [edges]
    out = []
    for e in edges:
        if not (isinstance(e, (tuple, list)) and len(e) == 2):
            raise ValueError("an edge is a pair of face names, e.g. ('plate.end', 'bore.side')")
        out.append((str(e[0]), str(e[1])))
    return out


class Shape:
    """An immutable solid (or several) with named faces.

    ``a + b``, ``a - b`` and ``a & b`` are union, difference and
    intersection. Faces are numbered ``0 … nfaces-1``; :meth:`names` lists
    the names, :meth:`faces` finds faces by name.
    """

    __slots__ = ("_b", "_dig", "_names")

    def __init__(self, brep):
        if not isinstance(brep, _core.Brep):
            raise TypeError("use the functions of skfemx.cad to build shapes")
        self._b = brep
        self._dig = None
        self._names = None

    def _digest(self):
        if self._dig is None:
            self._dig = self._b.digest()
        return self._dig

    # -- pickling: the kernel's binary encoding --------------------------
    def __getstate__(self):
        return self._b.to_bytes()

    def __setstate__(self, data):
        self._b = _core.Brep.from_bytes(data)
        self._dig = None
        self._names = None

    # -- faces and names --------------------------------------------------
    @property
    def face_names(self):
        """Each face's names, in face order."""
        if self._names is None:
            self._names = [tuple(sorted(n)) for n in self._b.faces()]
        return list(self._names)

    @property
    def nfaces(self):
        return len(self.face_names)

    @property
    def nsolids(self):
        return self._b.nsolids()

    def names(self):
        """All face names, sorted."""
        return sorted({n for ns in self.face_names for n in ns})

    def faces(self, *patterns):
        """Indices of the faces with a name matching any of ``patterns``
        (``fnmatch`` wildcards: ``"bore.*"``); all faces without patterns."""
        if not patterns:
            return np.arange(self.nfaces)
        return np.array([i for i, ns in enumerate(self.face_names)
                         if any(fnmatch.fnmatchcase(n, p) for n in ns for p in patterns)], dtype=np.int64)

    def _face_indices(self, which):
        if which is None:
            return []
        if isinstance(which, (str, int, np.integer)):
            which = [which]
        idx = []
        for w in which:
            if isinstance(w, (int, np.integer)):
                idx.append(int(w))
            else:
                hit = self.faces(w)
                if not len(hit):
                    raise CadError("no face is named %r; the names are %s" % (w, self.names()))
                idx.extend(int(i) for i in hit)
        return sorted(set(idx))

    # -- measures ---------------------------------------------------------
    @property
    def volume(self):
        return self._b.volume()

    @property
    def area(self):
        return self._b.area()

    @property
    def bbox(self):
        """``(min, max)`` corners of the tight bounding box."""
        lo, hi = self._b.bbox()
        return np.array(lo), np.array(hi)

    @property
    def size(self):
        """The bounding box diagonal."""
        lo, hi = self.bbox
        return float(np.linalg.norm(hi - lo))

    @property
    def centroid(self):
        return np.array(self._b.mass_properties()[1])

    @property
    def inertia(self):
        """The inertia tensor about the centroid, for unit density."""
        return np.array(self._b.mass_properties()[2])

    def face_areas(self):
        return np.array(self._b.face_areas())

    def check(self):
        """The validity checker's findings (empty for a valid solid)."""
        return self._b.check()

    def contains(self, points):
        """For points of shape ``(n, 3)``: 1 inside, 0 outside, -1 on the
        boundary (within the kernel's tolerance)."""
        p = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=np.float64)))
        return self._b.holds(p)

    # -- booleans -----------------------------------------------------------
    def __add__(self, other):
        return union(self, other)

    __or__ = __add__

    def __sub__(self, other):
        return difference(self, other)

    def __and__(self, other):
        return intersection(self, other)

    # -- features -----------------------------------------------------------
    def fillet(self, edges, radius, name="fillet"):
        """Round the edges where the faces named by each pair meet:
        ``s.fillet(("plate.end", "bore.side"), 1.5)``. The rounds are
        ``"<name>.round_<i>"``."""
        return _cached("cad_fillet", self, _pairs(edges), float(radius), name)

    def chamfer(self, edges, distance, name="chamfer"):
        """Bevel the edges named as in :meth:`fillet`; the bevels are
        ``"<name>.bevel_<i>"``."""
        return _cached("cad_chamfer", self, _pairs(edges), float(distance), name)

    def shell(self, thickness, open=(), inward=True, name="shell"):
        """Hollow the solid to a wall ``thickness`` thick, open through the
        faces ``open`` (names, patterns or indices). The cavity's faces are
        ``"<name>.inner"``."""
        return _cached("cad_shell", self, self._face_indices(open), float(thickness), bool(inward), name)

    def offset(self, distance, name="offset"):
        """Every face moved ``distance`` along its outward normal."""
        return _cached("cad_offset", self, float(distance), name)

    def draft(self, faces, angle, neutral=XY):
        """Tilt ``faces`` by ``angle`` degrees about their lines on the
        ``neutral`` plane, pulling along its normal."""
        return _cached("cad_draft", self, self._face_indices(faces), neutral._frame(), math.radians(angle))

    # -- placement ---------------------------------------------------------
    def moved(self, by):
        """Translated by ``by``."""
        return Shape(self._b.rigid(np.eye(3).tolist(), tuple(_vec(by))))

    def rotated(self, angle, axis=(0, 0, 1), origin=(0, 0, 0)):
        """Rotated by ``angle`` degrees about the line through ``origin``
        along ``axis``."""
        R, o = _rotation(axis, angle), _vec(origin)
        return Shape(self._b.rigid(R.tolist(), tuple(o - R @ o)))

    def mirrored(self, normal=(1, 0, 0), origin=(0, 0, 0)):
        """Mirrored in the plane through ``origin`` with ``normal``."""
        n, o = _vec(normal), _vec(origin)
        n = n / np.linalg.norm(n)
        M = np.eye(3) - 2 * np.outer(n, n)
        return Shape(self._b.similar(M.tolist(), tuple(o - M @ o)))

    def scaled(self, factor, origin=(0, 0, 0)):
        """Scaled by ``factor`` about ``origin``."""
        o = _vec(origin)
        return Shape(self._b.similar((factor * np.eye(3)).tolist(), tuple(o - factor * o)))

    # -- exchange ----------------------------------------------------------
    def to_step(self, name="part"):
        """STEP AP214 text; faces carry their names."""
        return self._b.to_step(name)

    def save(self, filename, name=None):
        """Write a STEP file (``.step`` or ``.stp``)."""
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".step", ".stp"):
            raise ValueError("Shape.save writes STEP files (.step, .stp)")
        with open(filename, "w") as f:
            f.write(self.to_step(name or os.path.splitext(os.path.basename(filename))[0]))

    @staticmethod
    def load(filename, name=None):
        """Read a STEP file; see :func:`read_step`."""
        return read_step(filename, name=name)

    # -- triangulation and plotting ----------------------------------------
    def _linear(self, linear):
        return float(linear) if linear is not None else 1e-3 * max(self.size, 1e-12)

    def tessellate(self, linear=None, angular=30.0):
        """A watertight triangulation within ``linear`` of the exact
        geometry (default 1/1000 of the size) and with normals turning by at
        most ``angular`` degrees across a triangle: ``(points (n, 3),
        triangles (m, 3), face of each triangle)``."""
        return self._b.tessellate(self._linear(linear), math.radians(angular))

    def edges(self, linear=None):
        """The edges between faces as polylines: ``[(points (k, 3), faces)]``."""
        return self._b.edges(self._linear(linear))

    def surface(self, linear=None, angular=30.0):
        """The triangulated boundary as a :class:`~skfemx.MeshTri` with three
        coordinates. Its subdomains are the face names (a face is in every
        subdomain it has a name for) and ``m.face`` is each triangle's face."""
        from ..mesh import MeshTri
        p, t, face = self.tessellate(linear, angular)
        tags = collections.defaultdict(list)
        for f, ns in enumerate(self.face_names):
            for n in ns:
                tags[n].append(f)
        m = MeshTri(np.ascontiguousarray(p.T), np.ascontiguousarray(t.T))
        subdomains = {n: np.flatnonzero(np.isin(face, fs)) for n, fs in tags.items()}
        m = m.with_subdomains(subdomains)
        m.face = face
        return m

    def plot(self, linear=None, **kwargs):
        """A :func:`~skfemx.visuals.web.plot` of the surface coloured by face;
        hovering shows the face's names."""
        from ..visuals.web import plot
        m = self.surface(linear)
        kwargs.setdefault("cmap", "turbo")
        kwargs.setdefault("edges", False)
        kwargs.setdefault("colorbar", False)
        p = plot(m, {"face": m.face.astype(np.float64)}, nrefs=0, **kwargs)
        p.data.meta["labels"] = {"face": [", ".join(ns) or "(unnamed)" for ns in self.face_names]}
        p.data.meta.update(cad=True, mesh="Shape", nelements=self.nfaces,
                           summary="%d faces · volume %.6g" % (self.nfaces, self.volume))
        return p

    def show(self, **kwargs):
        """Display :meth:`plot` (in the Workbench: in the viewer pane)."""
        return self.plot(**kwargs).show()

    # -- tetrahedral meshing -------------------------------------------------
    def mesh(self, h=None, size=None, facet_angle=25.0, facet_distance=None, radius_edge=2.0, gradation=0.3,
             max_vertices=2_000_000, optimize=30.0):
        """A tetrahedral mesh (:class:`~skfemx.MeshTet`) of the solid, by
        Delaunay refinement on the exact geometry. Boundary vertices lie on
        the faces, and ``m.boundaries[name]`` holds the facets on the faces
        carrying ``name`` (a face with no name is ``"face<i>"``).

        Parameters
        ----------
        h
            The largest element size: the circumradius of the tetrahedra and
            of the boundary triangles' surface balls (edges are about 1.6 h).
            Default: 1/15 of the bounding box diagonal.
        size
            Smaller sizes where wanted: a callable ``f(x)`` (``x`` of shape
            ``(3, n)``, vectorised), sampled on a grid; or ``(mesh, values)``,
            sizes per element or per vertex of an earlier mesh of the same
            domain, as :func:`refine_sizes` returns for adaptive remeshing.
        facet_angle, facet_distance, radius_edge
            Boundary triangles are refined below ``facet_angle`` degrees or
            farther than ``facet_distance`` from the surface; tetrahedra above
            the circumradius-to-shortest-edge ratio ``radius_edge``.
        gradation
            Background sizes grow by at most this much per unit length.
        max_vertices
            An error, not a hang, past this many vertices.
        optimize
            After refinement, improve the tetrahedra with dihedral angles below
            this many degrees (edge removal, 2-3 flips, smoothing; boundary
            triangles, tags and feature vertices kept); ``0`` keeps the mesh
            as refined, slivers included. ``m.mesh_stats["dihedral"]`` is the
            resulting range of dihedral angles.

        Sharp edges and corners are kept: edges between faces of different
        names, and creases, are protected (Delaunay refinement with protecting
        balls), their mesh edges are ``m.paths["a|b"]`` for the names ``a``,
        ``b`` of the faces they join, and boundary faces never straddle two
        CAD faces. ``m.mesh_stats`` reports what the refinement did.
        """
        from ..mesh import MeshTet
        h = float(h) if h is not None else self.size / 15
        grid, background = None, None
        if callable(size):
            grid = _sample_grid(size, *self.bbox)
        elif size is not None:
            background = _background(*size)
        d = _cached("cad_mesh", self, h, float(facet_angle), None if facet_distance is None else float(facet_distance),
                    float(radius_edge), int(max_vertices), grid, background,
                    None if background is None else float(gradation), float(optimize))
        m = MeshTet(np.ascontiguousarray(d["points"].T), np.ascontiguousarray(d["tets"].T))
        faces, patch = d["faces"], d["face_patch"]
        names = self.face_names

        def face_names(f):
            return names[f] if f < len(names) and names[f] else ("face%d" % f,)

        boundaries = {}
        if len(faces):
            ix = m._core.find_facets(np.ascontiguousarray(faces.T, dtype=np.int64))
            if np.any(ix < 0):  # pragma: no cover
                raise CadError("meshing: boundary triangles that are not facets of the mesh")
            for p in np.unique(patch):
                sel = ix[patch == p]
                for n in sorted({n for f in d["patch_faces"][p] for n in face_names(f)}):
                    boundaries[n] = np.union1d(boundaries.get(n, np.zeros(0, np.int64)), sel)
        m = m.with_boundaries(boundaries)
        # paths along the feature curves: "a|b" for the names of the faces they join
        ce = d["curve_edges"]
        if len(ce):
            eix = m._core.find_edges(np.ascontiguousarray(np.sort(ce, axis=1).T, dtype=np.int64))
            paths = {}
            for c, cf in enumerate(d["curve_faces"]):
                sel = eix[(d["curve_of_edge"] == c) & (eix >= 0)]
                if not len(sel):
                    continue
                for k in _path_names([face_names(f) for f in cf]):
                    paths[k] = np.union1d(paths.get(k, np.zeros(0, np.int64)), sel)
            if paths:
                m = m.with_paths(paths)
        m.mesh_stats = dict(d["stats"])
        if m.mesh_stats.get("bad_topology"):
            import warnings
            warnings.warn("meshing: %d boundary faces near sharp features have a vertex off the boundary; "
                          "ask for smaller elements" % m.mesh_stats["bad_topology"], stacklevel=2)
        return m

    def snap(self, mesh, min_ratio=0.1, tries=6, smooth=0):
        """``mesh`` with its boundary nodes moved onto this shape.

        For refinement that keeps to the geometry: ``shape.snap(m.refined(marked))``
        puts the vertices that bisection made on boundary edges onto the
        faces, edges and corners they belong to; the meshes stay nested. A
        node goes to the nearest point of its face, of the edge joining its
        two faces, or of the corner its faces share. The faces are named by
        the mesh's boundary tags (this shape's face names, as
        :meth:`mesh` gives them); untagged boundary facets are left alone.
        Quadratic meshes (:class:`~skfemx.MeshTet2`) have their boundary edge
        nodes moved too, which gives isoparametric elements on the exact
        geometry.

        A move that inverts an element, or shrinks its volume (smallest
        Jacobian, for quadratic meshes) below ``min_ratio`` times the
        straight element's, is halved, ``tries`` times at most, then left
        out. Tags are kept. ``m.snap_stats`` reports the moves.

        ``smooth=k`` then moves each interior vertex of a linear mesh towards
        the mean of its neighbours, ``k`` times, under the same guard (plain
        Laplacian smoothing, ``m.smoothed()``, can invert elements of graded
        meshes).
        """
        quadratic = bool(getattr(mesh, "_quadratic", False))
        if mesh.dim() != 3 or mesh.t.shape[0] != 4:
            raise ValueError("snap works on tetrahedral meshes (MeshTet, MeshTet2)")
        names = self.face_names
        name_faces = {}
        for name in mesh.boundaries:
            fs = frozenset(i for i, ns in enumerate(names) if name in ns)
            if fs:
                name_faces[name] = fs
        # each tagged facet's faces: those all its names agree on
        facet_set = {}
        for name, fs in name_faces.items():
            for f in np.asarray(mesh.boundaries[name]).ravel():
                f = int(f)
                facet_set[f] = facet_set[f] & fs if f in facet_set else fs
        facets = np.asarray(mesh.facets)
        node_sets = {}

        def add(node, fs):
            old, amb = node_sets.get(node, (frozenset(), False))
            node_sets[node] = (old | fs, amb or len(fs) > 1)

        for f, fs in facet_set.items():
            if fs:
                for v in facets[:, f]:
                    add(int(v), fs)
        nv = mesh.nvertices
        if quadratic and facet_set:
            tagged = np.array(sorted(f for f, fs in facet_set.items() if fs), dtype=np.int64)
            tri = facets[:, tagged]
            pairs = np.concatenate([tri[[0, 1]], tri[[1, 2]], tri[[0, 2]]], axis=1)
            edges = mesh._core.find_edges(np.ascontiguousarray(np.sort(pairs, axis=0), dtype=np.int64))
            owner = np.tile(tagged, 3)
            for e, f in zip(edges, owner):
                if e >= 0:
                    add(nv + int(e), facet_set[int(f)])
        d = np.array(mesh.doflocs, dtype=np.float64)
        stats = dict(nodes=len(node_sets), moved=0, shortened=0, left=0, max_move=0.0)
        if not node_sets:
            out = mesh._transformed(lambda dd: d)
            out.snap_stats = stats
            return out
        nodes = np.array(sorted(node_sets), dtype=np.int64)
        keys, groups = {}, np.empty(len(nodes), dtype=np.int64)
        for k, n in enumerate(nodes):
            fs, amb = node_sets[int(n)]
            key = (tuple(sorted(fs)), bool(amb))
            groups[k] = keys.setdefault(key, len(keys))
        sets = [(list(k[0]), k[1]) for k in sorted(keys, key=keys.get)]
        target = _core.cad_project(self._b, np.ascontiguousarray(d[:, nodes].T), groups, sets).T
        disp = target - d[:, nodes]
        t = np.asarray(mesh.t, dtype=np.int64)
        dofs = np.vstack([t, nv + np.asarray(mesh.t2e, dtype=np.int64)]) if quadratic else t
        measure = _p2_min_detj if quadratic else _tet_volumes
        straight = d.copy()
        if quadratic:  # the straight-sided reference: edge nodes at the edge midpoints
            e = np.asarray(mesh.edges)
            straight[:, nv:nv + e.shape[1]] = 0.5 * (d[:, e[0]] + d[:, e[1]])
        alpha = _guarded(d, nodes, disp, dofs, measure, min_ratio * measure(straight, dofs), tries)
        x = d.copy()
        x[:, nodes] += alpha * disp
        size = np.linalg.norm(disp, axis=0)
        stats.update(moved=int((alpha == 1).sum()), shortened=int(((alpha > 0) & (alpha < 1)).sum()),
                     left=int((alpha == 0).sum()), max_move=float(size.max()))
        if smooth:
            if quadratic:
                raise ValueError("smooth works on linear meshes only")
            inner = np.setdiff1d(np.arange(nv), np.unique(facets[:, mesh.boundary_facets()]))
            e = np.asarray(mesh.edges)
            for _ in range(int(smooth)):
                acc = np.zeros_like(x)
                cnt = np.zeros(nv)
                for a, b in ((0, 1), (1, 0)):
                    np.add.at(acc, (slice(None), e[a]), x[:, e[b]])
                    np.add.at(cnt, e[a], 1.0)
                move = acc[:, inner] / np.maximum(cnt[inner], 1) - x[:, inner]
                beta = _guarded(x, inner, move, dofs, measure, min_ratio * measure(x, dofs), tries)
                x[:, inner] += beta * move
            stats["smoothed"] = int(smooth)
        out = mesh._transformed(lambda dd: x)
        out.snap_stats = stats
        return out

    def __repr__(self):
        return "<Shape: %d solid(s), %d faces, volume %.6g>" % (self.nsolids, self.nfaces, self.volume)


# --------------------------------------------------------------------------
# Sizes for meshing
# --------------------------------------------------------------------------

def _path_names(face_name_sets):
    """``"a|b"`` for every pair of names of two different faces meeting at an edge."""
    out = set()
    for i, a in enumerate(face_name_sets):
        for b in face_name_sets[i + 1:]:
            for x in a:
                for y in b:
                    if x != y:
                        out.add("|".join(sorted((x, y))))
    return sorted(out)


def _sample_grid(f, lo, hi, n=40):
    """A size callable sampled on a grid over the box, for the mesher."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pad = 0.02 * np.linalg.norm(hi - lo)
    lo, hi = lo - pad, hi + pad
    span = hi - lo
    dims = np.maximum(2, np.ceil(n * span / span.max()).astype(int) + 1)
    axes = [np.linspace(lo[k], hi[k], dims[k]) for k in range(3)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), 0).reshape(3, -1, order="F")
    values = np.broadcast_to(np.asarray(f(X), dtype=np.float64), (X.shape[1],))
    if not np.all(values > 0):
        raise ValueError("sizes must be positive")
    step = span / (dims - 1)
    return (tuple(lo), tuple(step), tuple(int(d) for d in dims), np.ascontiguousarray(values))


def _background(mesh, values):
    """``(mesh, values)`` as the mesher's background: vertex values (the
    smallest of the elements around each vertex, when given per element)."""
    p = np.ascontiguousarray(np.asarray(mesh.p, dtype=np.float64).T)
    t = np.ascontiguousarray(np.asarray(mesh.t, dtype=np.int64).T)
    values = np.asarray(values, dtype=np.float64).ravel()
    if t.shape[1] != 4:
        raise ValueError("a background size mesh is a tetrahedral mesh")
    if len(values) == len(t):
        vv = np.full(len(p), np.inf)
        for k in range(4):
            np.minimum.at(vv, t[:, k], values)
        values = vv
    elif len(values) != len(p):
        raise ValueError("give one size per element or per vertex of the mesh")
    if not np.all(values > 0):
        raise ValueError("sizes must be positive")
    return (p, t, np.ascontiguousarray(values))


def _guarded(x, nodes, disp, dofs, measure, floor, tries):
    """Fractions of the moves ``disp`` of ``nodes`` that keep every element's
    ``measure`` above ``floor``: halved on the elements that fall below it,
    ``tries`` times, then zero."""
    alpha = np.ones(len(nodes))
    where = np.full(x.shape[1], -1, dtype=np.int64)
    where[nodes] = np.arange(len(nodes))
    for k in range(tries + 1):
        y = x.copy()
        y[:, nodes] += alpha * disp
        bad = measure(y, dofs) <= floor
        if not bad.any():
            return alpha
        hit = np.unique(where[dofs[:, bad]])
        hit = hit[hit >= 0]
        alpha[hit] = 0.0 if k >= tries - 1 else alpha[hit] * 0.5
    return alpha


def _tet_volumes(x, t):
    a, b, c, d = (x[:, t[k]] for k in range(4))
    return np.einsum("ij,ij->j", b - a, np.cross(c - a, d - a, axis=0)) / 6


# reference P2 tetrahedron: barycentric sample points (vertices, edge midpoints,
# centroid) and the gradients of the ten shape functions there; edges in
# skfemx's local order (0,1), (1,2), (0,2), (0,3), (1,3), (2,3)
_P2_EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]


def _p2_gradients():
    gl = np.array([[-1.0, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    pts = [np.eye(4)[i] for i in range(4)] + [0.5 * (np.eye(4)[a] + np.eye(4)[b]) for a, b in _P2_EDGES]
    pts.append(np.full(4, 0.25))
    out = []
    for lam in pts:
        g = [(4 * lam[i] - 1) * gl[i] for i in range(4)]
        g += [4 * (lam[a] * gl[b] + lam[b] * gl[a]) for a, b in _P2_EDGES]
        out.append(np.array(g))
    return np.array(out)  # (points, 10, 3)


_P2_GRADS = _p2_gradients()


def _p2_min_detj(x, dofs):
    """The smallest Jacobian determinant of each quadratic tetrahedron over
    eleven sample points (not a bound: a check)."""
    X = x[:, dofs]  # (3, 10, nel)
    J = np.einsum("dke,pkr->epdr", X, _P2_GRADS)  # (nel, points, 3, 3)
    return np.linalg.det(J).min(axis=1)


def element_sizes(mesh):
    """Each tetrahedron's size in the mesher's measure: the size that, given
    back to :meth:`Shape.mesh` as ``size=(mesh, element_sizes(mesh))``,
    makes elements like it again (0.87 times its mean edge length; about
    1.15 h for a mesh made with ``h``, measured on meshes of a ball)."""
    p, t = np.asarray(mesh.p), np.asarray(mesh.t)
    e = [np.linalg.norm(p[:, t[a]] - p[:, t[b]], axis=0) for a in range(4) for b in range(a + 1, 4)]
    return 0.87 * np.mean(e, axis=0)


def refine_sizes(mesh, eta, theta=0.5, factor=0.5, coarsen=None):
    """Target sizes for adaptive remeshing (``shape.mesh(size=(mesh, sizes))``)
    from error indicators ``eta`` per element: the smallest set of elements
    holding the fraction ``theta`` of ``sum(eta**2)`` (Dörfler marking) gets
    ``factor`` times its present size, the others keep theirs. With
    ``coarsen=c``, elements whose indicator is below ``c`` times the mean
    double their size."""
    eta = np.asarray(eta, dtype=np.float64).ravel()
    h = element_sizes(mesh)
    if len(eta) != len(h):
        raise ValueError("one indicator per element")
    order = np.argsort(-eta ** 2, kind="stable")
    cum = np.cumsum(eta[order] ** 2)
    k = int(np.searchsorted(cum, theta * cum[-1])) + 1 if cum[-1] > 0 else 0
    out = h.copy()
    out[order[:k]] *= factor
    if coarsen is not None:
        out[eta < coarsen * eta.mean()] *= 2.0
    return out


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------

def extrude(profile, distance, plane=XY, name="extrude"):
    """Sweep ``profile``, drawn on ``plane``, by ``distance`` along the
    plane's normal. The caps are ``start`` (on the plane) and ``end``; each
    side is named after its profile edge."""
    return _cached("cad_extrude", _loops(profile), plane._frame(), float(distance), name)


def revolve(profile, angle=360.0, axis=(0, 0, 1), origin=(0, 0, 0), plane=XZ, name="revolve"):
    """Turn ``profile``, drawn on ``plane``, by ``angle`` degrees about the
    line through ``origin`` along ``axis`` (in space). The default draws
    on the xz plane (u = x, v = z) and turns about the z axis."""
    return _cached("cad_revolve", _loops(profile), plane._frame(), tuple(_vec(origin)), tuple(_vec(axis)),
                   math.radians(angle), name)


def loft(sections, ruled=False, name="loft"):
    """Skin through ``[(profile, plane), …]`` in order. The first outline is
    ``start``, the last ``end``, the sides ``side``."""
    s = [(_loops(p), pl._frame()) for p, pl in sections]
    if len(s) < 2:
        raise ValueError("a loft needs two sections or more")
    return _cached("cad_loft", s, bool(ruled), name)


def _frame_at(base, axis):
    return Plane(base, axis)._frame()


def box(size, origin=(0, 0, 0), center=None, name="box"):
    """An axis-aligned box ``size = (lx, ly, lz)`` (or one number for a cube)
    from the corner ``origin``, or about ``center``. Its faces are ``start``
    (z min), ``end`` (z max), ``v_min``, ``u_max``, ``v_max``, ``u_min``
    (y min, x max, y max, x min)."""
    s = np.broadcast_to(np.asarray(size, dtype=np.float64), (3,))
    o = _vec(origin) if center is None else _vec(center) - s / 2
    return _cached("cad_primitive", "block", XY.moved(o)._frame(), [float(c) for c in s], name)


def cylinder(radius, height, base=(0, 0, 0), axis=(0, 0, 1), name="cylinder"):
    """A cylinder from ``base`` along ``axis``; faces ``start``, ``end``, ``side``."""
    return _cached("cad_primitive", "cylinder", _frame_at(base, axis), [float(radius), float(height)], name)


def sphere(radius, center=(0, 0, 0), name="sphere"):
    """A ball; its face is ``skin``."""
    return _cached("cad_primitive", "sphere", _frame_at(center, (0, 0, 1)), [float(radius)], name)


def cone(r_bottom, r_top, height, base=(0, 0, 0), axis=(0, 0, 1), name="cone"):
    """A frustum (or cone, with a zero radius); faces ``bottom``, ``side``, ``top``."""
    return _cached("cad_primitive", "cone", _frame_at(base, axis), [float(r_bottom), float(r_top), float(height)],
                   name)


def torus(major, minor, center=(0, 0, 0), axis=(0, 0, 1), name="torus"):
    """A ring torus about ``axis``."""
    return _cached("cad_primitive", "torus", _frame_at(center, axis), [float(major), float(minor)], name)


def ellipsoid(radii, center=(0, 0, 0), name="ellipsoid"):
    """An axis-aligned ellipsoid with semi-axes ``radii``."""
    return _cached("cad_primitive", "ellipsoid", _frame_at(center, (0, 0, 1)), [float(r) for r in _vec(radii)],
                   name)


def union(*shapes):
    """The union of the shapes."""
    shapes = _flat(shapes)
    if len(shapes) == 1:
        return shapes[0]
    if len(shapes) == 2:
        return _cached("cad_boolean", shapes[0], shapes[1], "union")
    return _cached("cad_union_all", shapes)


def difference(target, *tools):
    """``target`` with every tool cut away."""
    tools = _flat(tools)
    if len(tools) == 1:
        return _cached("cad_boolean", target, tools[0], "difference")
    return _cached("cad_difference_all", target, tools)


def intersection(a, b):
    """The common part of ``a`` and ``b``."""
    return _cached("cad_boolean", a, b, "intersection")


def _flat(shapes):
    out = []
    for s in shapes:
        if isinstance(s, Shape):
            out.append(s)
        elif isinstance(s, Iterable):
            out.extend(_flat(s))
        else:
            raise TypeError("expected shapes, got %r" % (s,))
    if not out:
        raise ValueError("no shapes given")
    return out


def read_step(source, name=None):
    """Read the solids of a STEP file (a filename, or its contents as bytes
    or text), united. Faces keep the names the file gives them; the
    others are named ``"<name>.<…>"`` (default: the file's stem)."""
    if isinstance(source, (bytes, bytearray)):
        data, name = bytes(source), name or "step"
    elif isinstance(source, str) and ("ISO-10303-21" in source[:200]):
        data, name = source.encode(), name or "step"
    else:
        with open(source, "rb") as f:
            data = f.read()
        name = name or os.path.splitext(os.path.basename(source))[0]
    return Shape(_core.cad_read_step(data, name))


# --------------------------------------------------------------------------
# Assemblies
# --------------------------------------------------------------------------

class Assembly:
    """Parts kept apart, with conformal contact faces: where two parts
    touch, both carry the same face, split alike. Made by :func:`assembly`.

    ``parts`` maps each part's name to its (imprinted) shape, and
    ``contacts`` lists ``(part a, face a, part b, face b)``.
    """

    def __init__(self, names, parts, contacts):
        self.parts = dict(zip(names, parts))
        self.contacts = [(names[a], fa, names[b], fb) for a, fa, b, fb in contacts]

    def __getitem__(self, name):
        return self.parts[name]

    def __iter__(self):
        return iter(self.parts.items())

    @property
    def volume(self):
        return sum(p.volume for p in self.parts.values())

    def contact_faces(self, part):
        """Indices of the faces of ``part`` that touch another part."""
        out = set()
        for a, fa, b, fb in self.contacts:
            if a == part:
                out.add(fa)
            if b == part:
                out.add(fb)
        return sorted(out)

    def plot(self, linear=None, **kwargs):
        """The parts' surfaces coloured by part."""
        from ..mesh import MeshTri
        from ..visuals.web import plot
        ps, ts, part, labels, off = [], [], [], [], 0
        lin = linear if linear is not None else 1e-3 * max(p.size for p in self.parts.values())
        for k, (n, s) in enumerate(self.parts.items()):
            p, t, _ = s.tessellate(lin)
            ps.append(p)
            ts.append(t + off)
            part.append(np.full(len(t), k, dtype=np.float64))
            labels.append(n)
            off += len(p)
        m = MeshTri(np.ascontiguousarray(np.vstack(ps).T), np.ascontiguousarray(np.vstack(ts).T))
        kwargs.setdefault("cmap", "turbo")
        kwargs.setdefault("edges", False)
        kwargs.setdefault("colorbar", False)
        p = plot(m, {"part": np.concatenate(part)}, nrefs=0, **kwargs)
        p.data.meta["labels"] = {"part": labels}
        p.data.meta.update(cad=True, mesh="Assembly", nelements=len(labels),
                           summary="%d parts · %d contacts" % (len(labels), len(self.contacts)))
        return p

    def show(self, **kwargs):
        return self.plot(**kwargs).show()

    def __repr__(self):
        return "<Assembly: parts %s, %d contact(s)>" % (list(self.parts), len(self.contacts))


def assembly(parts=None, glue="off", **named):
    """Imprint parts against each other: ``assembly(steel=a, rubber=b)`` or
    ``assembly({"steel": a, "rubber": b})``. With ``glue="off"`` parts that
    share material are refused; ``"partial"`` and ``"full"`` promise that
    they share none (faster; ``"full"`` when touching faces coincide
    whole)."""
    items = list((parts or {}).items()) + list(named.items())
    if len(items) < 2:
        raise ValueError("an assembly needs two parts or more")
    names = [n for n, _ in items]
    out, _sources, contacts = _cached("cad_imprint", [s for _, s in items], glue)
    return Assembly(names, [Shape(b) for b in out], contacts)
