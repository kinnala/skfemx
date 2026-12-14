"""Lazy meshes with scikit-fem names and reference orderings.

A mesh is only a recipe (arrays and a refinement count) until something
needs its data (``p``, ``t``, facets, a basis' dofs, assembly, ...).
"""

import itertools

import numpy as np

from . import _core
from .element import (
    ElementHex1, ElementHex2, ElementLineP1, ElementLineP2, ElementQuad1, ElementQuad2, ElementTetP1,
    ElementTetP2, ElementTriP1, ElementTriP2,
)

_NVC = {"line": 2, "tri": 3, "quad": 4, "tet": 4, "hex": 8}


class Mesh:
    _kind = None
    #: topological dimension (of the cells); the points may have more
    #: coordinates (``gdim()``: curves in 2D/3D, surfaces in 3D)
    _dim = None
    #: quadratic (curved) geometry: ``MeshTri2``, ``MeshQuad2``, ...
    _quadratic = False
    #: Point and cell data read from a mesh file by ``Mesh.load(...,
    #: read_data=True)``: ``{'point_data': {name: array}, 'cell_data': {name:
    #: array}}``, rows aligned with ``p`` and ``t``. ``None`` otherwise. Kept by
    #: ``with_boundaries``/``with_subdomains``/``with_paths``/``with_defaults``
    #: and by ``scaled``/``translated``/``morphed``/``smoothed`` (the rows
    #: stay aligned), dropped by ``refined`` and conversions.
    data = None

    def __init__(self, p=None, t=None, _boundaries=None, _subdomains=None, *, _parent=None, _nref=0,
                 _curved=False, _source=None, _gdim=None, _marked=None, sort_t=False, validate=None):
        # sort_t and validate: scikit-fem's options, accepted for
        # compatibility; skfemx never reorders the connectivity
        self._doflocs0 = None
        if _parent is None and _source is None:
            if p is None and self._quadratic:
                lin = self._linear_type()
                p0, t0 = lin._default()
                _source = lambda: _core.Mesh(self._kind, np.asarray(p0, float), np.asarray(t0, np.int64)).to_quadratic()
                _gdim = lin._dim
            else:
                if p is None:
                    p, t = self._default()
                p = np.asarray(p, dtype=np.float64)
                if p.ndim == 1:
                    p = p[None, :]
                if t is None:
                    t = self._default_t(p)
                t = np.asarray(t, dtype=np.int64)
                if t.ndim == 1:
                    t = t[:, None]
                if p.ndim != 2 or not self._dim <= p.shape[0] <= 3:
                    raise ValueError(f"p must have shape (d, N) with {self._dim} <= d <= 3")
                if self._quadratic and t.shape[0] == _NVC[self._kind]:
                    # doflocs numbered like the P2/Q2 DOFs: vertices first
                    if t.size and p.shape[1] <= int(t.max()):
                        raise ValueError(f"t refers to vertex {int(t.max())} but p has {p.shape[1]} columns")
                    if t.size and p.shape[1] == int(t.max()) + 1:
                        name = type(self).__name__
                        raise ValueError(
                            f"{name}(p, t) with t of the vertices needs the coordinates of all P2/Q2 nodes in "
                            f"p (doflocs), but p has the vertices only; use {name}.from_mesh("
                            f"{self._linear_type().__name__}(p, t)) for a mesh with straight sides")
                    self._doflocs0 = np.ascontiguousarray(p)
                    p = p[:, : int(t.max()) + 1 if t.size else 0]
                self._p0 = np.ascontiguousarray(p, dtype=np.float64)
                self._t0 = np.ascontiguousarray(t, dtype=np.int64)
                _gdim = self._p0.shape[0]
        elif _parent is not None:
            _gdim = _parent._gdim
        self._gdim_ = _gdim
        self._source = _source
        self._parent = _parent
        self._nref = _nref
        # adaptive refinement of the parent: the marked elements
        self._marked = _marked
        self._curved = _curved
        # tag specifications of this level: name -> ("pred", f, boundaries_only)
        # or ("ix", array[, orientation]); index sets of the parent reach a
        # refined mesh through the Rust refinement
        self._boundaries = {}
        self._subdomains = {}
        self._paths = {}
        # tags of the parent dropped by refined(skip_...=True)
        self._skip = (False, False, False)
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
                if self._parent is not None and self._marked is not None:
                    base = self._parent._core.refined_adaptive([int(e) for e in self._marked], self._curved,
                                                               *self._skip)
                elif self._parent is not None:
                    base = self._parent._core.refined(self._nref, self._curved, *self._skip)
                elif self._source is not None:
                    base = self._source()
                elif self._doflocs0 is not None:
                    base = _core.Mesh(self._kind, self._p0, self._t0, self._doflocs0)
                else:
                    base = _core.Mesh(self._kind, self._p0, self._t0)
                self._rs_base = base
            self._rs = self._resolve_tags(base)
        return self._rs

    def _resolve_tags(self, rs):
        if not self._boundaries and not self._subdomains and not self._paths:
            return rs
        b, s, o, pa, po = {}, {}, {}, {}, {}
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
        bedges = None
        for name, spec in self._paths.items():
            if spec[0] == "pred":
                mid = rs.edge_midpoints()
                ix = np.nonzero(np.broadcast_to(np.asarray(spec[1](mid)), mid.shape[1:]))[0]
                if spec[2]:
                    if bedges is None:
                        bedges = rs.boundary_edges()
                    ix = np.intersect1d(ix, bedges)
                pa[name] = ix
            else:
                pa[name] = spec[1]
                if spec[2] is not None:
                    po[name] = spec[2]

        def lists(d):
            return {k: [int(i) for i in v] for k, v in d.items()}
        return rs.with_tags(lists(b), lists(s), lists(o), lists(pa), lists(po))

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
        m._paths = dict(self._paths)
        if self.data is not None:
            m.data = {k: dict(v) for k, v in self.data.items()}
        m._rs = None  # tags are resolved again; the geometry is kept
        return m

    @property
    def _gdim(self):
        """Coordinates per point, known without materializing the mesh."""
        return self._gdim_

    def gdim(self):
        """Geometric dimension: the number of coordinates of the points."""
        return self._gdim

    @property
    def affine(self):
        """Straight-sided simplices (constant Jacobian per element)."""
        return self._kind in ("line", "tri", "tet") and not self._quadratic

    def refined(self, times_or_ix=1, curved=False, skip_boundaries=False, skip_subdomains=False,
                skip_paths=False):
        """Refined mesh (lazy): ``times_or_ix`` uniform refinements, or, with
        an array of element indices (or a boolean mask over the elements),
        adaptive refinement of those elements (lines, triangles and
        tetrahedra, with scikit-fem's algorithms and numbering). Index-set
        tags (boundaries, subdomains, paths) are refined with the mesh,
        keeping the inside of oriented boundaries and the direction of
        oriented paths; predicates are evaluated again on the refined mesh.
        ``skip_boundaries``, ``skip_subdomains`` and ``skip_paths`` drop
        those tags instead, as in scikit-fem.

        Quadratic meshes are refined through their linear mesh, as in
        scikit-fem: the new nodes lie on straight edges. With ``curved=True``
        they are placed by the quadratic map instead, so that curved
        boundaries stay curved."""
        curved = bool(curved) and self._quadratic
        skip = (bool(skip_boundaries), bool(skip_subdomains), bool(skip_paths))
        if not isinstance(times_or_ix, (int, np.integer)) or isinstance(times_or_ix, (bool, np.bool_)):
            if self._kind not in ("line", "tri", "tet"):
                raise NotImplementedError(f"adaptive refinement is not supported for {type(self).__name__}")
            ix = np.asarray(times_or_ix)
            if ix.dtype == bool:
                ix = np.nonzero(ix)[0]
            if ix.size and not np.issubdtype(ix.dtype, np.integer):
                raise TypeError("refined() takes a number of refinements or an array of element indices")
            ix = ix.astype(np.int64).ravel()
            if ix.size and ix.min() < 0:
                raise ValueError("element indices must be nonnegative")
            m = type(self)(_parent=self, _marked=ix, _curved=curved)
        elif times_or_ix == 0:
            return self
        else:
            m = None
        if m is not None:
            m._skip = skip
            for dst, src, dropped in [(m._boundaries, self._boundaries, skip[0]),
                                      (m._subdomains, self._subdomains, skip[1]), (m._paths, self._paths, skip[2])]:
                if not dropped:
                    dst.update({k: v for k, v in src.items() if v[0] == "pred"})
            return m
        own_ix = any(v[0] == "ix" for v in (*self._boundaries.values(), *self._subdomains.values(),
                                            *self._paths.values()))
        if (self._parent is not None and self._marked is None and self._rs is None and not own_ix
                and self._curved == curved and self._skip == skip):
            m = type(self)(_parent=self._parent, _nref=self._nref + int(times_or_ix), _curved=curved)
        else:
            m = type(self)(_parent=self, _nref=int(times_or_ix), _curved=curved)
        m._skip = skip
        keep = [(m._boundaries, self._boundaries, skip[0]), (m._subdomains, self._subdomains, skip[1]),
                (m._paths, self._paths, skip[2])]
        for dst, src, dropped in keep:
            if not dropped:
                dst.update({k: v for k, v in src.items() if v[0] == "pred"})
        return m

    def with_defaults(self):
        """Name the sides of the bounding box: left/right (x), bottom/top (y)
        and, in 3D, front/back (z), as in scikit-fem."""
        names = [("left", "right"), ("bottom", "top"), ("front", "back")][: self._gdim]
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

    def with_paths(self, paths, boundaries_only=False):
        """Name paths, sets of edges of a 3D mesh (as scikit-fem): values are
        predicates of the edge midpoints ``x``, arrays of edge indices, or
        oriented edge sets from ``edges_satisfying(..., tangent=...)``.
        ``boundaries_only`` keeps the edges on the boundary only."""
        self._check_paths_supported()
        m = self._copy()
        m._paths.update(self._specs(paths, boundaries_only))
        return m

    def _check_paths_supported(self):
        if self._dim != 3:
            raise ValueError("Paths are supported only for meshes with three-dimensional elements; use "
                             "boundaries for the edges of a two-dimensional mesh.")

    # -- coordinate transforms (lazy; topology and tags are shared) ----------
    def _transformed(self, f):
        """A lazy copy with the coordinates ``f(doflocs)``: of the vertices
        of linear meshes, of all P2/Q2 nodes of quadratic ones. Tags are those
        of this mesh, as index sets."""
        def build():
            rs = self._core
            d = np.asarray(f(np.array(rs.doflocs())), dtype=np.float64)
            return rs.with_coordinates(np.ascontiguousarray(d))
        m = type(self)(_source=build, _gdim=self._gdim)
        if self.data is not None:
            m.data = {k: dict(v) for k, v in self.data.items()}
        return m

    def _check_dim(self, arr, name):
        if len(arr) != self._gdim:
            raise ValueError("The length of '{}' ({}) must match the mesh dimension ({})."
                             .format(name, len(arr), self._gdim))

    def scaled(self, factors):
        """Scale each coordinate by a factor (a scalar scales all of them).
        Curved meshes stay curved: all nodes of quadratic meshes are scaled."""
        if np.ndim(factors) == 0:
            factors = self._gdim * [factors]
        self._check_dim(factors, "factors")
        return self._transformed(lambda d: np.array([d[i] * factors[i] for i in range(len(factors))]))

    def translated(self, diffs):
        """Translate by a vector, or by an array of shape ``(gdim, nnodes)``
        (one row per coordinate, e.g. a displacement of the nodes), or by
        ``diffs(doflocs)`` if callable."""
        if not callable(diffs):
            self._check_dim(diffs, "diffs")

        def f(d):
            v = diffs(d) if callable(diffs) else diffs
            self._check_dim(v, "diffs")
            return np.array([d[i] + v[i] for i in range(len(v))])
        return self._transformed(f)

    def morphed(self, *funcs):
        """Map the coordinates: ``funcs[i](p)`` is the new coordinate ``i``
        (``None`` keeps it), where ``p`` holds all nodes (``doflocs``) of
        quadratic meshes, so that they stay curved."""
        def f(d):
            p = d.copy()
            for i, fn in enumerate(funcs):
                if fn is not None:
                    p[i] = fn(d)
            return p
        return self._transformed(f)

    def smoothed(self, fixed_nodes=None):
        """Laplacian smoothing, as in scikit-fem: every vertex but the fixed
        ones (by default the boundary vertices) moves to the mean of its
        neighbours along the edges. Linear meshes only."""
        if self._quadratic:
            raise NotImplementedError("smoothed() is not supported for quadratic meshes")

        def f(d):
            rs = self._core
            nv = d.shape[1]
            if self._dim == 3:
                edges = rs.edges()
            elif self._dim == 2:
                edges = rs.facets()
            else:
                edges = rs.t()
            fixed = _boundary_vertices(rs) if fixed_nodes is None else np.asarray(fixed_nodes)
            nneighbors = np.bincount(edges.reshape(-1), minlength=nv)
            p = np.zeros(d.shape)
            p += np.array([np.bincount(edges[0], pi, minlength=nv) for pi in d[:, edges[1]]])
            p += np.array([np.bincount(edges[1], pi, minlength=nv) for pi in d[:, edges[0]]])
            p /= nneighbors
            p[:, fixed] = d[:, fixed]
            return p
        return self._transformed(f)

    # -- data (forces materialisation) --------------------------------------
    @property
    def p(self):
        return self._core.p()

    @property
    def t(self):
        return self._core.t()

    @property
    def doflocs(self):
        """Nodes of the geometry: the vertices of linear meshes, all P2/Q2
        nodes of quadratic ones (numbered like the P2/Q2 DOFs)."""
        return self._core.doflocs()

    @property
    def t2e_orient(self):
        """Orientation of the element edges (3D), ``(nedges per cell,
        nelements)``: 0 if the global direction (from the lower to the higher
        global vertex index, scikit-fem's convention) agrees with the local
        one, 1 if reversed."""
        return self._core.t2e_orient()

    @property
    def t2f_orient(self):
        """Orientation of the element facets, ``(nfacets per cell,
        nelements)``: the index of the vertex permutation taking the local
        facet to its global orientation (vertices by increasing global
        index), among scikit-fem's ``element_transforms._states``: 2 states
        for lines, 6 for triangles, 8 for quadrilaterals, 0 for points."""
        return self._core.t2f_orient()

    @property
    def facets(self):
        return self._core.facets()

    @property
    def edges(self):
        """Edges of 3D meshes, ``(2, nedges)``, the lower vertex index first."""
        return self._core.edges()

    @property
    def t2e(self):
        """Edges of each element of 3D meshes, ``(nedges per cell, nelements)``."""
        return self._core.t2e()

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
        """Topological dimension (of the cells)."""
        return self._dim

    @classmethod
    def _default_t(cls, p):
        raise ValueError("t is required")

    @classmethod
    def _linear_type(cls):
        return cls

    def boundary_facets(self):
        return self._core.boundary_facets()

    def _interior_facets(self):
        """Facets shared by two elements, sorted."""
        return np.nonzero(self.f2t[1] >= 0)[0]

    def boundary_nodes(self):
        return np.unique(self.facets[:, self.boundary_facets()])

    def interior_nodes(self):
        return np.setdiff1d(np.arange(self.nvertices), self.boundary_nodes())

    def boundary_edges(self):
        """Edges (3D) of the boundary facets, sorted."""
        return self._core.boundary_edges()

    def edges_satisfying(self, test, boundaries_only=False, tangent=None):
        """Edges (3D) whose midpoints satisfy ``test``. With ``tangent`` (a
        vector, or a function of the midpoints of the edges found returning
        one per edge), the edges are oriented along it: ``ori == 1`` means
        that the edge is traversed from ``edges[1]`` to ``edges[0]``."""
        self._check_paths_supported()
        mid = self._core.edge_midpoints()
        ix = np.nonzero(np.broadcast_to(np.asarray(test(mid)), mid.shape[1:]))[0]
        if boundaries_only:
            ix = np.intersect1d(ix, self.boundary_edges())
        if tangent is None:
            return ix
        if callable(tangent):
            tangent = tangent(mid[:, ix])
        tangent = np.asarray(tangent, dtype=np.float64)
        if tangent.ndim == 1:
            tangent = tangent[:, None]
        p, e = self.p, self.edges[:, ix]
        ori = (np.sum(tangent * (p[:, e[1]] - p[:, e[0]]), axis=0) < 0).astype(np.int64)
        return _Oriented(ix, ori)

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
    def paths(self):
        """Named paths (3D) as sorted arrays of edge indices; oriented paths
        have an ``ori`` attribute (0/1 per edge), like scikit-fem's
        ``OrientedBoundary``."""
        oris = self._core.path_orientations()
        return {k: _Oriented(v, oris[k]) if k in oris else v for k, v in self._core.paths().items()}

    @property
    def path_orientations(self):
        """For oriented paths: 0/1 per edge of ``paths[name]``, 1 if the path
        runs from ``edges[1, e]`` to ``edges[0, e]``."""
        return self._core.path_orientations()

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
        if facets is INTERIOR_FACETS:
            return self._interior_facets()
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
    normalize_facets = _resolve_facets

    def normalize_nodes(self, nodes):
        """Vertex indices from an index, indices, a predicate of the vertices,
        a point (a tuple of coordinates) or a list or set of these."""
        if isinstance(nodes, (int, np.integer)) and not isinstance(nodes, (bool, np.bool_)):
            return np.array([nodes])
        if isinstance(nodes, tuple):
            x = np.array(nodes, dtype=float)[:, None]
            return self.nodes_satisfying(lambda p: np.linalg.norm(p - x, axis=0) < 1e-12)
        if isinstance(nodes, np.ndarray):
            return np.nonzero(nodes)[0] if nodes.dtype == bool else nodes
        if isinstance(nodes, (list, set)):
            return np.unique(np.concatenate([np.atleast_1d(self.normalize_nodes(n)) for n in nodes]))
        if callable(nodes):
            return self.nodes_satisfying(nodes)
        raise NotImplementedError(f"cannot find nodes from {nodes!r}")

    def normalize_edges(self, edges):
        """Edge indices (3D) from an index, indices, a path name, a
        predicate of the edge midpoints or a list or set of these; ``None``:
        the edges of all paths."""
        self._check_paths_supported()
        if isinstance(edges, (int, np.integer)) and not isinstance(edges, (bool, np.bool_)):
            return np.array([edges], dtype=np.int64)
        if isinstance(edges, np.ndarray):
            return np.nonzero(edges)[0] if edges.dtype == bool else edges
        if edges is None:
            names = list(self.paths)
            if not names:
                raise ValueError("No paths defined; use Mesh.with_paths or give the edges explicitly.")
            return self.normalize_edges(names)
        if isinstance(edges, (tuple, list, set)):
            return np.unique(np.concatenate([np.asarray(self.normalize_edges(e)).ravel() for e in edges]))
        if callable(edges):
            return self.edges_satisfying(edges)
        if isinstance(edges, str):
            p = self.paths
            if edges not in p:
                raise KeyError(f"unknown path '{edges}'; use Mesh.with_paths")
            return p[edges]
        raise NotImplementedError(f"cannot find edges from {edges!r}")

    def __repr__(self):
        if self._rs is None:
            src = ""
            if self._parent is not None:
                src = "refined adaptively, " if self._marked is not None else f"refined {self._nref}x, "
            return f"<{type(self).__name__} ({src}not materialized)>"
        return f"<{type(self).__name__} with {self.nvertices} vertices and {self.nelements} elements>"

    # -- constructors -------------------------------------------------------
    @staticmethod
    def from_skfem(sm):
        """Convert a scikit-fem mesh (same ``p``, ``t``). Named boundaries and
        subdomains are carried over as index sets; facets are matched by their
        vertices, as facet numbering differs between the packages."""
        kinds = {"MeshTri1": MeshTri1, "MeshQuad1": MeshQuad1, "MeshTet1": MeshTet1, "MeshHex1": MeshHex1,
                 "MeshLine1": MeshLine1, "MeshTri2": MeshTri2, "MeshQuad2": MeshQuad2, "MeshTet2": MeshTet2,
                 "MeshHex2": MeshHex2}
        cls = kinds.get(type(sm).__name__)
        if cls is None:
            raise NotImplementedError(f"{type(sm).__name__} is not supported by skfemx")
        if cls._quadratic:
            # all nodes per element in the local DOF order: independent of
            # the edge and facet numbering, which differs between the packages
            out = cls(np.asarray(sm.doflocs, float), np.asarray(sm.dofs.element_dofs, np.int64))
        else:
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
        sp = getattr(sm, "paths", None) or {}
        if sp:
            rs = out._core
            pa = {}
            for name, ix in sp.items():
                pairs = np.ascontiguousarray(np.asarray(sm.edges)[:, np.asarray(ix, dtype=np.int64)], dtype=np.int64)
                e = rs.find_edges(pairs)
                if np.any(e < 0):
                    raise ValueError(f"path '{name}' has edges that are not in the mesh")
                ori = getattr(ix, "ori", None)
                if ori is not None:
                    # same traversal, expressed in skfemx's edges
                    start = np.where(np.asarray(ori) == 1, pairs[1], pairs[0])
                    pa[name] = _Oriented(e, (rs.edges()[0, e] != start).astype(np.int64))
                else:
                    pa[name] = e
            out = out.with_paths(pa)
        return out

    def to_skfem(self):
        """The equivalent scikit-fem mesh (needs scikit-fem), with tags."""
        import skfem
        name = type(self).__name__
        cls = getattr(skfem, name if name[-1] in "12" else name + "1")
        if self._quadratic:
            sm = cls(self.doflocs, self._core.geometry_nodes(), sort_t=False)
        else:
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
        pa = self.paths
        if pa:
            from skfem.generic_utils import OrientedBoundary
            sp = {}
            for name, ix in pa.items():
                pairs = self.edges[:, ix]
                se = _skfem_find_edges(sm, pairs)
                ori = getattr(ix, "ori", None)
                if ori is not None:
                    start = np.where(ori == 1, pairs[1], pairs[0])
                    se = OrientedBoundary(se, (np.asarray(sm.edges)[0, se] != start).astype(np.int64))
                sp[name] = se
            sm = sm.with_paths(sp)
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


class _InteriorFacets:
    """The default facets of InteriorFacetBasis (resolved when needed)."""

    def __repr__(self):
        return "interior facets"


INTERIOR_FACETS = _InteriorFacets()


class _Oriented(np.ndarray):
    """Facet indices with an ``ori`` attribute (like scikit-fem's OrientedBoundary)."""

    def __new__(cls, ix, ori):
        obj = np.asarray(ix, dtype=np.int64).view(cls)
        obj.ori = np.asarray(ori, dtype=np.int64)
        return obj


def _skfem_find_edges(sm, verts):
    """Indices of scikit-fem edges with the given vertex columns."""
    key = {tuple(c): i for i, c in enumerate(np.sort(np.asarray(sm.edges), axis=0).T)}
    return np.array([key[tuple(c)] for c in np.sort(verts, axis=0).T], dtype=np.int64)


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

    @classmethod
    def init_symmetric(cls):
        """The unit square split into four triangles at its centre (scikit-fem's
        mesh, connectivity sorted as scikit-fem's ``MeshTri1`` sorts it)."""
        p = [[0.0, 1.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 1.0, 0.5]]
        t = np.sort(np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [0, 3, 4]]).T, axis=0)
        return _tri_mesh(cls, p, t)

    @classmethod
    def init_lshaped(cls):
        """The L-shaped domain ``[-1, 1]^2 \\ (0, 1]^2`` in six triangles
        (scikit-fem's mesh, connectivity sorted as scikit-fem's ``MeshTri1``)."""
        p = [[0.0, 1.0, 0.0, -1.0, 0.0, -1.0, -1.0, 1.0], [0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 1.0, -1.0]]
        t = np.sort(np.array([[0, 1, 7], [0, 2, 6], [0, 6, 3], [0, 7, 4], [0, 4, 5], [0, 3, 5]]).T, axis=0)
        return _tri_mesh(cls, p, t)


def _tri_mesh(cls, p, t):
    """``cls(p, t)``, through the linear mesh for ``MeshTri2``."""
    if cls._quadratic:
        return cls.from_mesh(MeshTri1(p, t))
    return cls(p, t)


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


class MeshLine1(Mesh):
    """A one-dimensional mesh: ``p`` of shape ``(1, N)`` (or a 1D array), or
    ``(2, N)``/``(3, N)`` for curves in the plane and in space. Without
    ``t`` the points are joined in the given order, as with scikit-fem's
    ``MeshLine(p)``."""

    elem = ElementLineP1
    _kind, _dim = "line", 1

    @classmethod
    def _default(cls):
        return [[0.0, 1.0]], [[0], [1]]

    @classmethod
    def _default_t(cls, p):
        n = np.asarray(p).shape[-1]
        return np.vstack((np.arange(n - 1), np.arange(1, n)))

    @classmethod
    def init_tensor(cls, p):
        return cls(np.asarray(p, dtype=float))

    def __mul__(self, other):
        if isinstance(other, MeshLine1):
            return MeshQuad1.init_tensor(self.p[0], other.p[0])
        return NotImplemented

    def params(self):
        return np.abs(self.p[0, self.t[1]] - self.p[0, self.t[0]])

    def param(self):
        return float(np.max(self.params()))


MeshTri = MeshTri1
MeshQuad = MeshQuad1
MeshTet = MeshTet1
MeshHex = MeshHex1
MeshLine = MeshLine1


def _project_boundary(rs, nodes_of):
    """The Rust mesh with the given nodes moved to the unit sphere."""
    d = np.array(rs.doflocs())
    ix = nodes_of(rs)
    d[:, ix] /= np.linalg.norm(d[:, ix], axis=0)
    return rs.with_coordinates(np.ascontiguousarray(d))


def _boundary_vertices(rs):
    return np.unique(rs.facets()[:, rs.boundary_facets()])


def _boundary_nodes(rs):
    """All P2/Q2 nodes on the boundary facets of a quadratic Rust mesh."""
    spec = {"line": "LineP2", "tri": "TriP2", "quad": "QuadQ2", "tet": "TetP2", "hex": "HexQ2"}[rs.kind]
    return np.unique(_core.Basis(rs.linear(), spec).facet_dofs([int(f) for f in rs.boundary_facets()])[0])


def _refine_project(m, nrefs):
    """Refine ``nrefs`` times, moving the boundary vertices to the unit
    circle or sphere after each step (lazily)."""
    def build():
        rs = m._core
        for _ in range(nrefs):
            rs = _project_boundary(rs.refined(1), _boundary_vertices)
        return rs
    return type(m)(_source=build, _gdim=m._gdim)


def _init_circle(cls, nrefs=3, smoothed=False):
    if smoothed:
        raise NotImplementedError("init_circle(smoothed=True) is not supported")
    p = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]).T
    t = np.array([[0, 1, 2], [0, 1, 4], [0, 2, 3], [0, 3, 4]]).T
    return _refine_project(cls(p, t), nrefs)


def _init_sphere(cls, nrefs=3):
    """The surface of the unit sphere (triangles in 3D)."""
    def build():
        x = np.linspace(-1.0, 1.0, 3)
        tet = MeshTet1.init_tensor(x, x, x)._core
        f = tet.facets()[:, tet.boundary_facets()]
        ix, inv = np.unique(f, return_inverse=True)
        rs = _core.Mesh("tri", np.ascontiguousarray(tet.p()[:, ix]),
                        np.ascontiguousarray(inv.reshape(f.shape), dtype=np.int64))
        for _ in range(nrefs):
            rs = rs.refined(1)
            rs = _core.Mesh("tri", np.ascontiguousarray(rs.p() / np.linalg.norm(rs.p(), axis=0)), rs.t())
        return rs
    return cls(_source=build, _gdim=3)


def _init_ball(cls, nrefs=3):
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                  [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]).T
    t = np.array([[0, 1, 2, 3], [0, 4, 5, 6], [0, 1, 2, 6], [0, 1, 3, 5],
                  [0, 2, 3, 4], [0, 4, 5, 3], [0, 4, 6, 2], [0, 5, 6, 1]]).T
    return _refine_project(cls(p, t), nrefs)


MeshTri1.init_circle = classmethod(_init_circle)
MeshTri1.init_sphere = classmethod(_init_sphere)
MeshTet1.init_ball = classmethod(_init_ball)


class _QuadraticMesh:
    """Quadratic (curved) meshes: the linear topology (``p``, ``t``: the
    vertices) and ``doflocs``, the coordinates of all P2/Q2 nodes numbered
    like the DOFs of the P2/Q2 element on the linear mesh (vertices, then
    edges, facets and interiors; skfemx's numbering of the edges and facets,
    which differs from scikit-fem's). The geometry is mapped with the P2/Q2
    element in every basis.

    ``Mesh(doflocs, t)``: ``t`` of the vertices and ``doflocs`` in that
    numbering (e.g. ``m.doflocs`` of a skfemx mesh), or ``t`` listing all
    nodes of each element in the local DOF order (6 for triangles, 9 for
    quadrilaterals, 10 for tetrahedra, 27 for hexahedra), as external formats
    and scikit-fem's ``Mesh.__post_init__`` take them; the second form does
    not depend on how the edges are numbered (``Mesh.from_skfem`` uses it).
    """

    _quadratic = True

    @classmethod
    def from_mesh(cls, mesh):
        """Quadratic mesh with straight sides: the extra nodes at the edge,
        facet and cell midpoints of ``mesh`` (lazy)."""
        return cls(_source=lambda: mesh._core.to_quadratic(), _gdim=mesh._gdim)

    @classmethod
    def init_tensor(cls, *xs):
        """The tensor-product mesh of the linear class, with straight sides
        (``from_mesh``). Also serves ``MeshTri2.init_sqsymmetric``.
        scikit-fem's quadratic ``init_tensor`` has no edge nodes and fails
        when a basis is built on it."""
        return cls.from_mesh(cls._linear_type().init_tensor(*xs))

    def to_linear(self):
        """The linear mesh of the vertices (same topology)."""
        lin = self._linear_type()
        return lin(_source=lambda: self._core.linear(), _gdim=self._gdim)

    @classmethod
    def _linear_type(cls):
        return next(b for b in cls.__mro__[1:] if issubclass(b, Mesh) and not getattr(b, "_quadratic", False))


class MeshTri2(_QuadraticMesh, MeshTri1):
    """A quadratic triangular mesh."""

    elem = ElementTriP2

    @classmethod
    def init_circle(cls, nrefs=3, smoothed=False):
        """The unit disk with its boundary nodes on the circle."""
        m = cls.from_mesh(MeshTri1.init_circle(nrefs=nrefs, smoothed=smoothed))
        return cls(_source=lambda: _project_boundary(m._core, _boundary_nodes), _gdim=2)

    @classmethod
    def init_sphere(cls, nrefs=3):
        """The unit sphere (all nodes on the sphere), a surface in 3D."""
        m = cls.from_mesh(MeshTri1.init_sphere(nrefs=nrefs))
        return cls(_source=lambda: _project_boundary(m._core, lambda rs: np.arange(rs.doflocs().shape[1])), _gdim=3)


class MeshQuad2(_QuadraticMesh, MeshQuad1):
    """A quadratic quadrilateral mesh."""

    elem = ElementQuad2


class MeshTet2(_QuadraticMesh, MeshTet1):
    """A quadratic tetrahedral mesh."""

    elem = ElementTetP2

    @classmethod
    def init_ball(cls, nrefs=3):
        """The unit ball with its boundary nodes on the sphere."""
        m = cls.from_mesh(MeshTet1.init_ball(nrefs=nrefs))
        return cls(_source=lambda: _project_boundary(m._core, _boundary_nodes), _gdim=3)


class MeshHex2(_QuadraticMesh, MeshHex1):
    """A quadratic hexahedral mesh."""

    elem = ElementHex2
