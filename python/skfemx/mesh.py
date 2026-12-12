"""Lazy meshes with scikit-fem names and reference orderings.

A mesh is only a recipe (arrays and a refinement count) until something
needs its data (``p``, ``t``, facets, a basis' dofs, assembly, ...).
"""

import itertools

import numpy as np

from . import _core
from .element import ElementHex1, ElementQuad1, ElementTetP1, ElementTriP1


class Mesh:
    _kind = None
    _dim = None
    #: Point and cell data read from a mesh file by ``Mesh.load(...,
    #: read_data=True)``: ``{'point_data': {name: array}, 'cell_data': {name:
    #: array}}``, rows aligned with ``p`` and ``t``. ``None`` otherwise. Kept by
    #: ``with_boundaries``/``with_subdomains``/``with_defaults`` (same ``p``,
    #: ``t``), dropped by ``refined`` and conversions.
    data = None

    def __init__(self, p=None, t=None, _boundaries=None, _subdomains=None, *, _parent=None, _nref=0):
        if _parent is None:
            if p is None:
                p, t = self._default()
            self._p0 = np.ascontiguousarray(p, dtype=np.float64)
            self._t0 = np.ascontiguousarray(t, dtype=np.int64)
            if self._p0.ndim != 2 or self._p0.shape[0] != self._dim:
                raise ValueError(f"p must have shape ({self._dim}, N)")
        self._parent = _parent
        self._nref = _nref
        # tag specifications of this level: name -> ("pred", f, boundaries_only)
        # or ("ix", array[, orientation]); index sets of the parent reach a
        # refined mesh through the Rust refinement
        self._boundaries = {}
        self._subdomains = {}
        self._rs_base = None
        self._rs = None
        if _boundaries:
            self._boundaries = self._specs(_boundaries, True)
        if _subdomains:
            self._subdomains = self._specs(_subdomains, None)

    # -- laziness -----------------------------------------------------------
    @property
    def _core(self):
        """The Rust mesh (with resolved tags); built and refined on first use."""
        if self._rs is None:
            base = self._rs_base
            if base is None:
                if self._parent is not None:
                    base = self._parent._core.refined(self._nref)
                else:
                    base = _core.Mesh(self._kind, self._p0, self._t0)
                self._rs_base = base
            self._rs = self._resolve_tags(base)
        return self._rs

    def _resolve_tags(self, rs):
        if not self._boundaries and not self._subdomains:
            return rs
        b, s, o = {}, {}, {}
        bfacets = None
        for name, spec in self._boundaries.items():
            if spec[0] == "pred":
                mid = rs.facet_midpoints()
                ix = np.nonzero(np.broadcast_to(np.asarray(spec[1](mid)), mid.shape[1:]))[0]
                if spec[2]:
                    if bfacets is None:
                        bfacets = rs.boundary_facets()
                    ix = np.intersect1d(ix, bfacets)
                b[name] = ix
            else:
                b[name] = spec[1]
                if spec[2] is not None:
                    o[name] = spec[2]
        for name, spec in self._subdomains.items():
            if spec[0] == "pred":
                mid = rs.element_midpoints()
                s[name] = np.nonzero(np.broadcast_to(np.asarray(spec[1](mid)), mid.shape[1:]))[0]
            else:
                s[name] = spec[1]
        return rs.with_tags(
            {k: [int(i) for i in v] for k, v in b.items()},
            {k: [int(i) for i in v] for k, v in s.items()},
            {k: [int(i) for i in v] for k, v in o.items()},
        )

    @staticmethod
    def _specs(tags, boundaries_only):
        out = {}
        for name, v in tags.items():
            if not isinstance(name, str):
                raise TypeError("tag names must be strings")
            if callable(v):
                out[name] = ("pred", v, boundaries_only)
                continue
            ori = getattr(v, "ori", None)  # scikit-fem's OrientedBoundary
            ix = np.asarray(v)
            if ix.dtype == bool:
                ix = np.nonzero(ix)[0]
            if ix.size and not np.issubdtype(ix.dtype, np.integer):
                raise TypeError(f"tag '{name}' must be a predicate or an array of indices")
            ix = ix.astype(np.int64).ravel()
            if ix.size and ix.min() < 0:
                raise ValueError(f"tag '{name}' has negative indices")
            if ori is not None:
                ori = np.asarray(ori, dtype=np.int64).ravel()
            out[name] = ("ix", ix, ori)
        return out

    @property
    def is_materialized(self):
        return self._rs is not None

    def _copy(self):
        m = type(self).__new__(type(self))
        m.__dict__.update(self.__dict__)
        m._boundaries = dict(self._boundaries)
        m._subdomains = dict(self._subdomains)
        if self.data is not None:
            m.data = {k: dict(v) for k, v in self.data.items()}
        m._rs = None  # tags are resolved again; the geometry is kept
        return m

    def refined(self, times_or_ix=1):
        """Uniformly refined mesh (lazy). Index-set tags are refined with the
        mesh; predicates are evaluated again on the refined mesh."""
        if not isinstance(times_or_ix, (int, np.integer)):
            raise NotImplementedError("adaptive refinement is not supported")
        if times_or_ix == 0:
            return self
        own_ix = any(v[0] == "ix" for v in (*self._boundaries.values(), *self._subdomains.values()))
        if self._parent is not None and self._rs is None and not own_ix:
            m = type(self)(_parent=self._parent, _nref=self._nref + int(times_or_ix))
        else:
            m = type(self)(_parent=self, _nref=int(times_or_ix))
        m._boundaries = {k: v for k, v in self._boundaries.items() if v[0] == "pred"}
        m._subdomains = {k: v for k, v in self._subdomains.items() if v[0] == "pred"}
        return m

    def with_defaults(self):
        """Name the sides of the bounding box: left/right (x), bottom/top (y)
        and, in 3D, front/back (z), as in scikit-fem."""
        names = [("left", "right"), ("bottom", "top"), ("front", "back")][: self._dim]
        p = self.p
        lo, hi = p.min(axis=1), p.max(axis=1)
        tol = 1e-10 * max(1.0, float(np.max(hi - lo)))
        b = {}
        for d, (a, z) in enumerate(names):
            b[a] = (lambda x, d=d, v=lo[d]: np.abs(x[d] - v) < tol)
            b[z] = (lambda x, d=d, v=hi[d]: np.abs(x[d] - v) < tol)
        return self.with_boundaries(b)

    def with_boundaries(self, boundaries, boundaries_only=True):
        """Name boundaries: values are predicates of the facet midpoints ``x``
        or arrays of facet indices."""
        m = self._copy()
        m._boundaries.update(self._specs(boundaries, boundaries_only))
        return m

    def with_subdomains(self, subdomains):
        """Name subdomains: values are predicates of the element midpoints
        ``x`` or arrays of element indices."""
        m = self._copy()
        m._subdomains.update(self._specs(subdomains, None))
        return m

    # -- data (forces materialisation) --------------------------------------
    @property
    def p(self):
        return self._core.p()

    @property
    def t(self):
        return self._core.t()

    @property
    def doflocs(self):
        return self.p

    @property
    def facets(self):
        return self._core.facets()

    @property
    def t2f(self):
        return self._core.t2f()

    @property
    def f2t(self):
        return self._core.f2t()

    @property
    def nvertices(self):
        return self._core.nverts

    @property
    def nelements(self):
        return self._core.nelems

    @property
    def nfacets(self):
        return self._core.nfacets

    @property
    def nedges(self):
        return self._core.nedges

    def dim(self):
        return self._dim

    def boundary_facets(self):
        return self._core.boundary_facets()

    def boundary_nodes(self):
        return np.unique(self.facets[:, self.boundary_facets()])

    def facets_satisfying(self, test, boundaries_only=False):
        mid = self._core.facet_midpoints()
        ix = np.nonzero(np.broadcast_to(np.asarray(test(mid)), mid.shape[1:]))[0]
        if boundaries_only:
            ix = np.intersect1d(ix, self.boundary_facets())
        return ix

    def elements_satisfying(self, test):
        mid = self._core.element_midpoints()
        return np.nonzero(np.broadcast_to(np.asarray(test(mid)), mid.shape[1:]))[0]

    def nodes_satisfying(self, test, boundaries_only=False):
        ix = np.nonzero(np.broadcast_to(np.asarray(test(self.p)), self.p.shape[1:]))[0]
        if boundaries_only:
            ix = np.intersect1d(ix, self.boundary_nodes())
        return ix

    @property
    def boundaries(self):
        """Named boundaries as sorted arrays of facet indices."""
        return self._core.boundaries()

    @property
    def subdomains(self):
        """Named subdomains as sorted arrays of element indices."""
        return self._core.subdomains()

    @property
    def boundary_orientations(self):
        """For boundaries read with a side (e.g. scikit-fem's encoding):
        0/1 per facet of ``boundaries[name]``; the element ``f2t[ori, f]``
        is on the inside."""
        return self._core.orientations()

    def element_midpoints(self):
        return self._core.element_midpoints()

    def boundary_tags(self, names=None):
        """Named boundaries as a piecewise constant field on the facets, for
        plotting: ``plot(*m.boundary_tags())``. Each facet gets ``i + 1`` if it
        belongs to ``names[i]`` (the last one wins) and 0 if it has no name."""
        from .visuals.data import FacetMesh
        tags = self.boundaries
        facets = [self.boundary_facets()] if names is None else []
        names = list(tags) if names is None else list(names)
        facets = np.unique(np.concatenate(facets + [tags[k] for k in names]).astype(np.int64))
        ix = np.full(self.nfacets, -1, dtype=np.int64)
        ix[facets] = np.arange(len(facets))
        y = np.zeros(len(facets))
        for i, name in enumerate(names):
            y[ix[tags[name]]] = i + 1
        return FacetMesh(self, facets), y

    def subdomain_tags(self, names=None):
        """Named subdomains as an elementwise constant field, for plotting:
        ``plot(*m.subdomain_tags())``."""
        tags = self.subdomains
        names = list(tags) if names is None else list(names)
        y = np.zeros(self.nelements)
        for i, name in enumerate(names):
            y[tags[name]] = i + 1
        return self, y

    def _resolve_facets(self, facets):
        """Facet indices from None (boundary), a name, names, a predicate or indices."""
        if facets is None:
            return self.boundary_facets()
        if isinstance(facets, str):
            b = self.boundaries
            if facets not in b:
                raise KeyError(f"unknown boundary '{facets}'; use Mesh.with_boundaries")
            return b[facets]
        if callable(facets):
            return self.facets_satisfying(facets)
        if isinstance(facets, (set, list, tuple)) and facets and all(isinstance(f, str) for f in facets):
            return np.unique(np.concatenate([self._resolve_facets(f) for f in facets]))
        return np.asarray(facets, dtype=np.int64)

    def _resolve_elements(self, elements):
        """Element indices from None (all), a name, names, a predicate or indices."""
        if elements is None:
            return np.arange(self.nelements)
        if isinstance(elements, str):
            s = self.subdomains
            if elements not in s:
                raise KeyError(f"unknown subdomain '{elements}'; use Mesh.with_subdomains")
            return s[elements]
        if callable(elements):
            return self.elements_satisfying(elements)
        if isinstance(elements, (set, list, tuple)) and elements and all(isinstance(e, str) for e in elements):
            return np.unique(np.concatenate([self._resolve_elements(e) for e in elements]))
        e = np.asarray(elements)
        if e.dtype == bool:
            return np.nonzero(e)[0]
        return e.astype(np.int64)

    normalize_elements = _resolve_elements

    def __repr__(self):
        if self._rs is None:
            src = f"refined {self._nref}x, " if self._parent is not None else ""
            return f"<{type(self).__name__} ({src}not materialized)>"
        return f"<{type(self).__name__} with {self.nvertices} vertices and {self.nelements} elements>"

    # -- constructors -------------------------------------------------------
    @staticmethod
    def from_skfem(sm):
        """Convert a scikit-fem mesh (same ``p``, ``t``). Named boundaries and
        subdomains are carried over as index sets; facets are matched by their
        vertices, as facet numbering differs between the packages."""
        kinds = {"MeshTri1": MeshTri1, "MeshQuad1": MeshQuad1, "MeshTet1": MeshTet1, "MeshHex1": MeshHex1}
        cls = kinds.get(type(sm).__name__)
        if cls is None:
            raise NotImplementedError(f"{type(sm).__name__} is not supported by skfemx")
        out = cls(np.asarray(sm.p, float), np.asarray(sm.t, np.int64))
        sb = getattr(sm, "boundaries", None) or {}
        if sb:
            rs = out._core
            b, o = {}, {}
            for name, ix in sb.items():
                ix = np.asarray(ix, dtype=np.int64)
                f = rs.find_facets(np.ascontiguousarray(np.asarray(sm.facets)[:, ix], dtype=np.int64))
                if np.any(f < 0):
                    raise ValueError(f"boundary '{name}' has facets that are not in the mesh")
                b[name] = f
                ori = getattr(sb[name], "ori", None)
                if ori is not None:
                    # same inside element, expressed in skfemx's f2t
                    inside = np.asarray(sm.f2t)[np.asarray(ori, dtype=np.int64), ix]
                    o[name] = (rs.f2t()[1, f] == inside).astype(np.int64)
            out = out.with_boundaries({k: _Oriented(v, o[k]) if k in o else v for k, v in b.items()})
        ss = getattr(sm, "subdomains", None) or {}
        if ss:
            out = out.with_subdomains({k: np.asarray(v, dtype=np.int64) for k, v in ss.items()})
        return out

    def to_skfem(self):
        """The equivalent scikit-fem mesh (needs scikit-fem), with tags."""
        import skfem
        cls = getattr(skfem, type(self).__name__.rstrip("1") + "1")
        sm = cls(self.p, self.t, sort_t=False)
        b = self.boundaries
        if b:
            oris = self.boundary_orientations
            sb = {}
            for name, ix in b.items():
                sf = _skfem_find_facets(sm, self.facets[:, ix])
                if name in oris:
                    from skfem.generic_utils import OrientedBoundary
                    inside = self.f2t[oris[name].astype(np.int64), ix]
                    sf = OrientedBoundary(sf, (np.asarray(sm.f2t)[1, sf] == inside).astype(np.int64))
                sb[name] = sf
            sm = sm.with_boundaries(sb)
        s = self.subdomains
        if s:
            sm = sm.with_subdomains({k: v for k, v in s.items()})
        return sm

    def draw(self, visuals=None, **kwargs):
        """Interactive plot of the mesh (``skfemx.visuals.web.draw``)."""
        from .visuals import get_backend
        return get_backend(visuals).draw(self, **kwargs)

    def plot(self, x, visuals=None, **kwargs):
        """Interactive plot of vertex or element values
        (``skfemx.visuals.web.plot``)."""
        from .visuals import get_backend
        return get_backend(visuals).plot(self, x, **kwargs)

    @classmethod
    def load(cls, filename, **kwargs):
        """Read a mesh file (Gmsh ``.msh``, VTK ``.vtk``/``.vtu``)."""
        from .io import load
        return load(filename, **kwargs)

    def save(self, filename, point_data=None, cell_data=None, **kwargs):
        """Write the mesh and optional fields (Gmsh ``.msh``, VTK ``.vtk``/``.vtu``)."""
        from .io import save
        return save(self, filename, point_data=point_data, cell_data=cell_data, **kwargs)

    @classmethod
    def init_tensor(cls, *xs):
        raise NotImplementedError

    @classmethod
    def _default(cls):
        raise NotImplementedError


class _Oriented(np.ndarray):
    """Facet indices with an ``ori`` attribute (like scikit-fem's OrientedBoundary)."""

    def __new__(cls, ix, ori):
        obj = np.asarray(ix, dtype=np.int64).view(cls)
        obj.ori = np.asarray(ori, dtype=np.int64)
        return obj


def _skfem_find_facets(sm, verts):
    """Indices of scikit-fem facets with the given vertex columns."""
    key = {tuple(c): i for i, c in enumerate(np.sort(np.asarray(sm.facets), axis=0).T)}
    return np.array([key[tuple(c)] for c in np.sort(verts, axis=0).T], dtype=np.int64)


class MeshTri1(Mesh):
    elem = ElementTriP1
    _kind, _dim = "tri", 2

    @classmethod
    def _default(cls):
        return [[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], [[0, 1], [1, 2], [2, 3]]

    @classmethod
    def init_tensor(cls, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        nx, ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing="ij")
        p = np.vstack((X.ravel(), Y.ravel()))
        ix = np.arange(nx * ny).reshape(nx, ny)
        a, b = ix[:-1, :-1].ravel(), ix[1:, :-1].ravel()
        c, d = ix[1:, 1:].ravel(), ix[:-1, 1:].ravel()
        t = np.hstack((np.vstack((a, b, d)), np.vstack((b, c, d))))
        return cls(p, t)

    @classmethod
    def init_sqsymmetric(cls):
        return cls.init_tensor([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])


class MeshQuad1(Mesh):
    elem = ElementQuad1
    _kind, _dim = "quad", 2

    @classmethod
    def _default(cls):
        return [[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]], [[0], [1], [2], [3]]

    @classmethod
    def init_tensor(cls, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        nx, ny = len(x), len(y)
        X, Y = np.meshgrid(x, y, indexing="ij")
        p = np.vstack((X.ravel(), Y.ravel()))
        ix = np.arange(nx * ny).reshape(nx, ny)
        t = np.vstack((ix[:-1, :-1].ravel(), ix[1:, :-1].ravel(), ix[1:, 1:].ravel(), ix[:-1, 1:].ravel()))
        return cls(p, t)


class MeshTet1(Mesh):
    elem = ElementTetP1
    _kind, _dim = "tet", 3

    @classmethod
    def _default(cls):
        p = [[0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
             [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
             [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
        t = [[0, 3, 2, 2, 1], [1, 5, 3, 3, 2], [2, 1, 6, 1, 4], [3, 7, 7, 7, 7]]
        return p, t

    @classmethod
    def init_tensor(cls, x, y, z):
        """Each box is split into six tetrahedra (Kuhn subdivision)."""
        x, y, z = (np.asarray(a, float) for a in (x, y, z))
        n = (len(x), len(y), len(z))
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        p = np.vstack((X.ravel(), Y.ravel(), Z.ravel()))
        ix = np.arange(np.prod(n)).reshape(n)
        def corner(dx, dy, dz):
            return ix[dx:n[0] - 1 + dx, dy:n[1] - 1 + dy, dz:n[2] - 1 + dz].ravel()
        ts = []
        for perm in itertools.permutations(range(3)):
            off = [0, 0, 0]
            verts = [corner(*off)]
            for axis in perm:
                off[axis] = 1
                verts.append(corner(*off))
            ts.append(np.vstack(verts))
        return cls(p, np.hstack(ts))


class MeshHex1(Mesh):
    elem = ElementHex1
    _kind, _dim = "hex", 3

    # reference vertex coordinates (scikit-fem ordering)
    _ref = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])

    @classmethod
    def _default(cls):
        p = [[0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
             [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
             [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]
        # same as scikit-fem: local vertex i sits at 1 - (reference vertex i)
        t = [[0], [1], [2], [3], [4], [5], [6], [7]]
        return p, t

    @classmethod
    def init_tensor(cls, x, y, z):
        x, y, z = (np.asarray(a, float) for a in (x, y, z))
        n = (len(x), len(y), len(z))
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        p = np.vstack((X.ravel(), Y.ravel(), Z.ravel()))
        ix = np.arange(np.prod(n)).reshape(n)
        t = np.vstack([
            ix[dx:n[0] - 1 + dx, dy:n[1] - 1 + dy, dz:n[2] - 1 + dz].ravel()
            for dx, dy, dz in 1 - cls._ref
        ])
        return cls(p, t)


MeshTri = MeshTri1
MeshQuad = MeshQuad1
MeshTet = MeshTet1
MeshHex = MeshHex1
