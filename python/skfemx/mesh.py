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

    def __init__(self, p=None, t=None, *, _parent=None, _nref=0, _boundaries=None):
        if _parent is None:
            if p is None:
                p, t = self._default()
            self._p0 = np.ascontiguousarray(p, dtype=np.float64)
            self._t0 = np.ascontiguousarray(t, dtype=np.int64)
            if self._p0.shape[0] != self._dim:
                raise ValueError(f"p must have shape ({self._dim}, N)")
        self._parent = _parent
        self._nref = _nref
        self._boundaries = dict(_boundaries or {})
        self._rs = None

    # -- laziness -----------------------------------------------------------
    @property
    def _core(self):
        """The Rust mesh; built (and refined) on first use."""
        if self._rs is None:
            if self._parent is not None:
                self._rs = self._parent._core.refined(self._nref)
            else:
                self._rs = _core.Mesh(self._kind, self._p0, self._t0)
        return self._rs

    @property
    def is_materialized(self):
        return self._rs is not None

    def refined(self, times_or_ix=1):
        """Uniformly refined mesh (lazy)."""
        if not isinstance(times_or_ix, (int, np.integer)):
            raise NotImplementedError("adaptive refinement is not supported")
        if times_or_ix == 0:
            return self
        if self._parent is not None and self._rs is None:
            return type(self)(_parent=self._parent, _nref=self._nref + times_or_ix, _boundaries=self._boundaries)
        return type(self)(_parent=self, _nref=times_or_ix, _boundaries=self._boundaries)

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
        """Name boundaries using predicates of the facet midpoints ``x``."""
        b = dict(self._boundaries)
        for k, v in boundaries.items():
            b[k] = (v, boundaries_only)
        m = type(self).__new__(type(self))
        m.__dict__.update(self.__dict__)
        m._boundaries = b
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

    @property
    def boundaries(self):
        return {k: self.facets_satisfying(f, bo) for k, (f, bo) in self._boundaries.items()}

    def _resolve_facets(self, facets):
        """Facet indices from None (boundary), a name, names, a predicate or indices."""
        if facets is None:
            return self.boundary_facets()
        if isinstance(facets, str):
            if facets not in self._boundaries:
                raise KeyError(f"unknown boundary '{facets}'; use Mesh.with_boundaries")
            f, bo = self._boundaries[facets]
            return self.facets_satisfying(f, bo)
        if callable(facets):
            return self.facets_satisfying(facets)
        if isinstance(facets, (set, list, tuple)) and facets and all(isinstance(f, str) for f in facets):
            return np.unique(np.concatenate([self._resolve_facets(f) for f in facets]))
        return np.asarray(facets, dtype=np.int64)

    def __repr__(self):
        if self._rs is None:
            src = f"refined {self._nref}x, " if self._parent is not None else ""
            return f"<{type(self).__name__} ({src}not materialized)>"
        return f"<{type(self).__name__} with {self.nvertices} vertices and {self.nelements} elements>"

    # -- constructors -------------------------------------------------------
    @staticmethod
    def from_skfem(sm):
        """Convert a scikit-fem mesh (same p, t layout). Named boundaries are
        carried over by facet midpoint, as facet numbering differs."""
        kinds = {"MeshTri1": MeshTri1, "MeshQuad1": MeshQuad1, "MeshTet1": MeshTet1, "MeshHex1": MeshHex1}
        cls = kinds.get(type(sm).__name__)
        if cls is None:
            raise NotImplementedError(f"{type(sm).__name__} is not supported by skfemx")
        out = cls(np.asarray(sm.p, float), np.asarray(sm.t, np.int64))
        b = {}
        for name, ix in (getattr(sm, "boundaries", None) or {}).items():
            mids = sm.p[:, sm.facets[:, np.asarray(ix)]].mean(axis=1)
            keys = {tuple(r) for r in np.round(mids.T, 10)}
            b[name] = (lambda x, keys=keys: np.array([tuple(r) in keys for r in np.round(x.T, 10)]))
        return out.with_boundaries(b, boundaries_only=False) if b else out

    @classmethod
    def load(cls, filename, **kwargs):
        """Read a mesh file through scikit-fem (and meshio)."""
        try:
            import skfem
        except ImportError as e:
            raise ImportError("Mesh.load needs scikit-fem and meshio") from e
        return Mesh.from_skfem(skfem.Mesh.load(filename, **kwargs))

    @classmethod
    def init_tensor(cls, *xs):
        raise NotImplementedError

    @classmethod
    def _default(cls):
        raise NotImplementedError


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
