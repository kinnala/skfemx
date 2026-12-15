"""Lazy bases (CellBasis/Basis and FacetBasis) and degree-of-freedom views."""

import numpy as np

from . import _core
from .element import Element, ElementComposite, ElementVector
from .expr import FunctionExpr


class AbstractBasis:
    def __init__(self, mesh, elem, intorder=None, facets=None, _facet=False, side=0, _edges=None, _edge=False):
        if not isinstance(elem, Element):
            raise TypeError("elem must be an skfemx element")
        if elem.cell != mesh._kind:
            raise ValueError(f"{elem!r} is not defined on {type(mesh).__name__} cells")
        self.mesh = mesh
        self.elem = elem
        self._intorder = intorder
        self._facets_spec = facets
        self._edges_spec = _edges
        # what the basis integrates over: "cell", "facet" or "edge"
        self._kind = "edge" if _edge else ("facet" if _facet else "cell")
        self._is_facet = _facet
        self._side = int(side)
        self._rs = None
        self._facets = None
        self._eind = None
        self._geom = None
        self._sig = None
        self._projectors = {}

    # -- laziness -----------------------------------------------------------
    @property
    def _core(self):
        """The Rust basis (dof numbering + quadrature); built on first use."""
        if self._rs is None:
            facets = None
            if self._kind == "edge":
                e = self.mesh.normalize_edges(self._edges_spec)
                ori = getattr(e, "ori", None)
                self._eind = e if ori is not None else np.asarray(e, dtype=np.int64)
                edges = [int(i) for i in np.asarray(e).ravel()]
                ori = None if ori is None else [int(o) for o in np.asarray(ori).ravel()]
                self._rs = _core.Basis(self.mesh._core, self.elem.spec, self._intorder, edges=edges, edge_ori=ori)
                return self._rs
            if self._is_facet:
                facets = [int(f) for f in self.mesh._resolve_facets(self._facets_spec)]
                self._facets = np.asarray(facets, dtype=np.int64)
            self._rs = _core.Basis(self.mesh._core, self.elem.spec, self._intorder, facets, self._side)
        return self._rs

    @property
    def is_materialized(self):
        return self._rs is not None

    # -- skfem-like attributes (these build dofs, but never assemble) --------
    @property
    def N(self):
        return self._core.N

    @property
    def Nbfun(self):
        return self._core.nbfun

    @property
    def nelems(self):
        return self._core.nelems

    @property
    def intorder(self):
        return self._core.intorder

    @property
    def X(self):
        """Reference quadrature points, ``(dim, nqp)`` (facet bases: in the
        facet reference coordinates), as scikit-fem."""
        return self._core.reference_quadrature()[0]

    @property
    def W(self):
        """Reference quadrature weights, ``(nqp,)``."""
        return self._core.reference_quadrature()[1]

    @property
    def quadrature(self):
        return self.X, self.W

    @property
    def nqp(self):
        """Number of quadrature points per element (facet)."""
        return self._core.nqp

    def _facet_list(self):
        self._core
        return self._facets

    def _entity_list(self):
        """The facets (facet bases) or edges (edge bases) integrated over."""
        self._core
        return self._facets if self._kind == "facet" else self._eind

    def __matmul__(self, other):
        """The traces of both bases at the same points, with the same DOF
        numbering (scikit-fem's ``b1 @ b2``, e.g. the two sides of the
        interior facets): forms take ``(u1, u2, v1, v2, w)``."""
        return CompositeBasis(self, other, equal_dofnum=True)

    def __mul__(self, other):
        """Bases at the same points with stacked DOF numberings (scikit-fem's
        ``b1 * b2``)."""
        return CompositeBasis(self, other)

    @property
    def _qsig(self):
        if self._sig is None:
            from .fields import QuadratureSignature
            self._sig = QuadratureSignature(self)
        return self._sig

    @property
    def element_dofs(self):
        return self._core.element_dofs()

    @property
    def doflocs(self):
        return self._core.doflocs()

    @property
    def nodal_dofs(self):
        """The DOFs of the vertices, ``(DOFs per vertex, nvertices)``
        (scikit-fem's ``nodal_dofs``)."""
        return self._core.entity_dof_array(0)

    @property
    def edge_dofs(self):
        """The DOFs of the edges (3D), ``(DOFs per edge, nedges)``."""
        return self._core.entity_dof_array(1)

    @property
    def facet_dofs(self):
        """The DOFs of the facets, ``(DOFs per facet, nfacets)``."""
        return self._core.entity_dof_array(2)

    @property
    def interior_dofs(self):
        """The interior DOFs of the elements, ``(DOFs per element, nelements)``."""
        return self._core.entity_dof_array(3)

    def zeros(self):
        return np.zeros(self.N)

    def dofnames(self):
        return self._core.dofnames()

    # -- dofs -----------------------------------------------------------------
    def get_dofs(self, facets=None, elements=None, nodes=None, skip=None, edges=None):
        """Global DOFs, as a lazy :class:`DofsView` (scikit-fem's ``get_dofs``).

        * ``facets``: the DOFs on facets (their vertices, edges and the
          facets): ``None`` = whole boundary, a boundary name (see
          ``Mesh.with_boundaries``) or names, a predicate of the facet
          midpoints or facet indices;
        * ``elements``: the DOFs of elements (their vertices, edges, facets
          and interiors): a subdomain name or names, a predicate of the element
          midpoints, indices or a boolean mask;
        * ``nodes``: the DOFs of vertices: indices, a predicate of the
          vertices, or a point as a tuple;
        * ``edges`` (3D): the DOFs of edges and of their vertices: a path name
          (see ``Mesh.with_paths``) or names, a predicate of the edge midpoints
          or edge indices.

        ``skip``: DOF names to leave out."""
        if elements is not None:
            view = DofsView(self, elements, kind="elements")
        elif nodes is not None:
            view = DofsView(self, nodes, kind="nodes")
        elif edges is not None:
            view = DofsView(self, edges, kind="edges")
        else:
            view = DofsView(self, facets)
        if skip is not None:
            skip = [skip] if isinstance(skip, str) else list(skip)
            return view.all([n for n in set(self._local_names()) if n not in skip])
        return view

    def _local_names(self):
        return self._core.dofnames()

    # -- fields ---------------------------------------------------------------
    def interpolate(self, x, **kwargs):
        """A lazy :class:`~skfemx.Field` at the quadrature points.

        * ``interpolate(x)`` with a DOF vector (array, list or lazy vector of
          length ``N``, copied now): as scikit-fem, with ``.grad``; a tuple
          of fields (one per component) on composite bases.
        * ``interpolate(f, **w)`` with a callable (an skfemx extension):
          the form-language expression ``f(w)``, where ``w`` is the object
          forms get (``w.x``, ``w.h``, ``w.n`` on facet bases and the keyword
          arguments, classified as in ``assemble``; a 1D array of length
          ``N`` is interpolated on this basis automatically). Passed to
          ``assemble`` on a basis with the same quadrature it is compiled
          into the form; ``.value``/``np.asarray`` evaluate it in Rust.
        """
        from .fields import Field, _ExprNode, dof_fields, normalize_args
        from .lazy import LazyVector
        if isinstance(x, Field):
            raise TypeError(f"interpolate() expects a DOF vector or a callable, got {x!r}")
        if callable(x) and not isinstance(x, (np.ndarray, LazyVector)):
            return Field(_ExprNode(x, self, normalize_args(kwargs, self)))
        if kwargs:
            raise TypeError("keyword arguments are only accepted with a callable: interpolate(f, **w)")
        if isinstance(x, (np.ndarray, list)):
            x = np.array(x, dtype=np.float64)
            if x.ndim != 1 or x.shape[0] != self.N:
                raise ValueError(f"Input array has wrong size: expected a DOF vector of length N={self.N}, got shape {x.shape}")
        elif not isinstance(x, LazyVector) and not callable(getattr(x, "evaluate", None)):
            raise TypeError(
                f"interpolate() expects a DOF vector (array, list or lazy vector) or a callable "
                f"f(w), got {type(x).__name__}")
        return dof_fields(self, x)

    # -- quadrature-point quantities (as scikit-fem) --------------------------
    def _geometry(self):
        if self._geom is None:
            from .fields import QuadratureField, _readonly
            g = self._core.quadrature_geometry()
            self._geom = {k: QuadratureField(_readonly(v), signature=self._qsig) for k, v in g.items()}
        return self._geom

    def global_coordinates(self):
        """Quadrature points, ``(gdim, nelems, nqp)``."""
        return self._geometry()["x"]

    def mesh_parameters(self):
        """``|det J| ** (1 / dim)`` at the quadrature points, ``(nelems, nqp)``."""
        return self._geometry()["h"]

    @property
    def dx(self):
        """Quadrature weights times ``|det J|``, ``(nelems, nqp)``."""
        return self._geometry()["dx"]

    def zero_w(self, dtype=None):
        """Zeros of shape ``(nelems, nqp)`` (scikit-fem's ``zero_w``; ``zeros``
        is the DOF vector)."""
        from .fields import QuadratureField
        return QuadratureField(np.zeros((self.nelems, self.nqp)), signature=self._qsig)

    def default_parameters(self):
        """``{'x': ..., 'h': ...}`` (and ``'n'``, ``'t'`` where defined), as scikit-fem."""
        g = self._geometry()
        return {k: g[k] for k in ("x", "h", "n", "t") if k in g}

    # -- L2 projection ----------------------------------------------------------
    def project(self, interp, elements=None, facets=None, dtype=None):
        """L2 projection onto this basis (scikit-fem's ``Basis.project``).

        ``interp`` may be a number, a callable of the global coordinates
        ``x`` (as in scikit-fem; compiled when it is written with operations
        the form language supports, evaluated on ``global_coordinates()``
        otherwise), a :class:`~skfemx.Field` (a DOF field of any basis on the
        mesh, or an expression, which is compiled into the right-hand side),
        a :class:`~skfemx.QuadratureField` or an array of shape ``(...,
        nelems, nqp)``, or a tuple of these for composite bases.

        The mass matrix and its Cholesky factorization are computed once
        per basis (and set of free DOFs) and cached: repeated projections
        cost one right-hand side assembly and two triangular solves.
        """
        from .fields import Field, QuadratureField, normalize_arg
        from .forms import LinearForm
        from .helpers import inner
        if dtype not in (None, float, np.float64):
            raise NotImplementedError("only real-valued projections are supported")
        if elements is not None and facets is not None:
            raise ValueError("give at most one of elements and facets")
        ncomp = len(self._components())
        parts = tuple(interp) if isinstance(interp, (tuple, list)) and ncomp > 1 else (interp,)
        if len(parts) != ncomp:
            raise ValueError(f"project: {len(parts)} parts given for {ncomp} components")
        args = {}
        rhs_basis = self
        for i, f in enumerate(parts):
            f = self._as_projectable(f)
            f = normalize_arg(f"f{i}", f, self, copy=False)
            sig = None
            if isinstance(f, Field) and not f.is_dof_field:
                sig = f.basis._qsig
            elif isinstance(f, QuadratureField) and f.signature is not None:
                sig = f.signature
            if sig is not None and sig != rhs_basis._qsig:
                rhs_basis = self._twin(sig)
            args[f"f{i}"] = f
        names = list(args)

        def rhs(*a):
            w = a[-1]
            return sum(inner(w[n], v) for n, v in zip(names, a[:-1]))
        b = np.asarray(LinearForm(rhs).assemble(rhs_basis, **args))
        I = None
        if elements is not None:
            I = np.asarray(self.get_dofs(elements=elements))
        elif self._kind == "edge":
            I = np.asarray(self.get_dofs(edges=self._entity_list()))
        elif facets is not None or self._is_facet:
            I = np.asarray(self.get_dofs(facets=facets if facets is not None else self._facet_list()))
        x = np.zeros(self.N)
        chol = self._projector(I)
        if I is None:
            return chol.solve(b)
        x[I] = chol.solve(np.ascontiguousarray(b[I]))
        return x

    def _as_projectable(self, f):
        """scikit-fem's convention: callables of the global coordinates."""
        from .expr import Expr, as_expr
        from .fields import Field, QuadratureField
        if not callable(f) or isinstance(f, (Field, QuadratureField, np.ndarray)):
            return f
        try:
            as_expr(f(Expr("x", shape=(self.mesh._gdim,))))
            compiled = True
        except Exception:
            compiled = False
        if compiled:
            return self.interpolate(lambda w: f(w.x))
        return np.asarray(f(self.global_coordinates()), dtype=np.float64)

    def _twin(self, sig):
        """This element on the quadrature of ``sig`` (for right-hand sides
        given on another basis of the mesh)."""
        b = type(self)._like(self, self.elem)
        b._intorder = sig.intorder
        if b._qsig != sig:
            raise ValueError(
                f"quadrature data was created on a different quadrature ({sig!r}) than the basis "
                f"being assembled ({self._qsig!r})")
        return b

    def _projector(self, I):
        """Cached Cholesky factorization of the mass matrix (restricted to
        the DOFs ``I``)."""
        key = None if I is None else np.asarray(I, dtype=np.int64).tobytes()
        chol = self._projectors.get(key)
        if chol is None:
            # Discontinuous (DG) elements: the mass matrix is block diagonal,
            # and the projection should invert it element by element instead
            # (hook: no DG elements yet; P0 has a diagonal mass matrix and
            # goes through the sparse Cholesky below).
            from .forms import BilinearForm
            from .helpers import inner
            n = len(self._components())
            mass = BilinearForm(lambda *a: sum(inner(u, v) for u, v in zip(a[:n], a[n:2 * n])))
            M = mass.assemble(self, cache=True).evaluate()
            if I is not None:
                M = M.submatrix([int(i) for i in I], [int(i) for i in I])
            chol = M.cholesky()
            self._projectors[key] = chol
        return chol

    def _components(self):
        """[(is_vector, vdim, spec)] without materialising the mesh."""
        elems = self.elem.elems if isinstance(self.elem, ElementComposite) else [self.elem]
        out = []
        for e in elems:
            # ElementVector and the vector-valued (Piola) elements
            vec = isinstance(e, ElementVector) or e.provides != ()
            out.append((vec, e.vdim if vec else 1, e.spec))
        return out

    def _provides(self):
        elems = self.elem.elems if isinstance(self.elem, ElementComposite) else [self.elem]
        return [getattr(e, "provides", ()) for e in elems]

    def _args(self, role):
        # gradients have gdim components (tangential gradients on curves and
        # surfaces embedded in a higher dimension)
        gdim = self.mesh._gdim
        return [FunctionExpr(role, c, vdim, gdim, vec, provides=pr)
                for c, ((vec, vdim, _), pr) in enumerate(zip(self._components(), self._provides()))]

    def split_indices(self):
        """Global dofs of each component of a composite basis."""
        return [self._core.component_dofs(c) for c in range(len(self._components()))]

    def split_bases(self):
        return [type(self)._like(self, comp_elem) for comp_elem in self._component_elements()]

    def _component_elements(self):
        return self.elem.elems if isinstance(self.elem, ElementComposite) else [self.elem]

    def split(self, x):
        """Split a solution of a composite basis into ``[(x_c, basis_c), ...]``."""
        x = np.asarray(x)
        return [(x[ix], b) for ix, b in zip(self.split_indices(), self.split_bases())]

    def with_element(self, elem):
        """The same mesh, items and quadrature with another element (as
        scikit-fem): data at quadrature points can be shared between them."""
        b = type(self)._like(self, elem)
        b._intorder = self.intorder
        return b

    # -- visualization --------------------------------------------------------
    def refinterp(self, y, nrefs=1):
        """Refine and interpolate (for plotting): a discontinuous linear mesh
        of the subdivided elements and the values of ``y`` at its vertices
        (component by component), as scikit-fem."""
        from .visuals.data import sample
        data = sample(self, y, nrefs=nrefs)
        w = data.point_data["u"]
        return data.to_mesh(), np.ascontiguousarray(np.asarray(w).T).flatten()

    def plot(self, x, visuals=None, **kwargs):
        """Interactive plot of a DOF vector (``skfemx.visuals.web.plot``)."""
        from .visuals import get_backend
        return get_backend(visuals).plot(self, x, **kwargs)

    def plot3(self, x, visuals=None, **kwargs):
        """Plot with the field as elevation (two-dimensional meshes)."""
        from .visuals import get_backend
        return get_backend(visuals).plot3(self, x, **kwargs)

    def draw(self, visuals=None, **kwargs):
        """Interactive plot of the mesh."""
        from .visuals import get_backend
        return get_backend(visuals).draw(self.mesh, **kwargs)

    def sample(self, x=None, nrefs=None, elements=None):
        """Sample a DOF vector for visualization (``skfemx.visuals.data.sample``)."""
        from .visuals.data import sample
        return sample(self, x, nrefs=nrefs, elements=elements)

    def __repr__(self):
        return f"<{type(self).__name__}({type(self.mesh).__name__}, {self.elem!r})>"


class CellBasis(AbstractBasis):
    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, elements=None, **kwargs):
        if mapping is not None or quadrature is not None or elements is not None:
            raise NotImplementedError("mapping/quadrature/elements arguments are not supported")
        super().__init__(mesh, elem, intorder=intorder)

    @staticmethod
    def _like(b, elem):
        return CellBasis(b.mesh, elem, intorder=b._intorder)

    def boundary(self, facets=None, intorder=None, quadrature=None):
        """The :class:`FacetBasis` of the same mesh and element on ``facets``
        (the boundary by default), as scikit-fem."""
        if quadrature is not None:
            raise NotImplementedError("quadrature arguments are not supported")
        return FacetBasis(self.mesh, self.elem, facets=facets, intorder=intorder)

    def probes(self, x):
        """The matrix whose product with a DOF vector gives its values at the
        points ``x``, ``(gdim, npts)`` (scikit-fem's ``probes``): ``(ncomp *
        npts, N)``, the rows of the scalar components of vector elements one
        after the other. Points outside of the mesh raise ``ValueError``."""
        from .lazy import SparseLiteral
        x = np.ascontiguousarray(np.atleast_2d(np.asarray(x, dtype=np.float64)))
        return SparseLiteral(self._core.probes(x))

    def interpolator(self, y):
        """A function of points ``x`` (``(gdim, ...)``) returning the values of
        the DOF vector ``y`` there (scikit-fem's ``interpolator``)."""
        from .lazy import evaluate
        y = np.asarray(evaluate(y), dtype=np.float64)
        comps = self._components()
        lead = (comps[0][1],) if len(comps) == 1 and comps[0][0] else ()

        def interpfun(x):
            x = np.asarray(x, dtype=np.float64)
            shape = x.shape
            out = np.asarray(self.probes(x.reshape(shape[0], -1)).evaluate().matvec(y))
            return out.reshape(lead + shape[1:])
        return interpfun


Basis = CellBasis


class FacetBasis(AbstractBasis):
    """Integration over facets: the boundary by default, or the given
    facets. ``side=1`` takes the traces from the second element of interior
    facets (``f2t[1]``), at the points of side 0 (in the same order) and with
    the normal of side 0, outward from ``f2t[0]``, as in scikit-fem. On
    curves the facets are the end points (``w.n`` is the outward unit
    tangent), on surfaces in 3D the boundary edges (``w.n`` is the outward
    conormal, tangent to the surface)."""

    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, facets=None, side=0, **kwargs):
        if mapping is not None or quadrature is not None:
            raise NotImplementedError("mapping/quadrature arguments are not supported")
        super().__init__(mesh, elem, intorder=intorder, facets=facets, _facet=True, side=side)

    @staticmethod
    def _like(b, elem):
        return type(b)(b.mesh, elem, intorder=b._intorder, facets=b._facets_spec, side=b._side)

    @property
    def find(self):
        """The facets integrated over (scikit-fem's ``find``)."""
        return self._facet_list()

    @property
    def normals(self):
        """Unit normals, ``(gdim, nfacets, nqp)`` as in scikit-fem: outward
        from the element ``f2t[0]`` of each facet, also on ``side=1`` (whose
        points are those of side 0, in the same order)."""
        return self._geometry()["n"]

    def facet_orientation(self):
        """Global orientation sign of each facet at each point, ``(nfacets,
        nqp)``: ``sign * n`` is the same normal from both sides of a facet
        (scikit-fem's ``entity_normal`` of the vertices sorted by global
        index; on the points of 1D meshes the direction of increasing
        reference coordinate of the curve)."""
        return self._core.facet_normals()[1]


class InteriorFacetBasis(FacetBasis):
    """Integration over interior facets (all of them by default), for error
    estimators and interior penalty / DG methods. ``side=0`` takes the traces
    of the element ``f2t[0]``, ``side=1`` of ``f2t[1]``, at the same points
    with the same normal (outward from ``f2t[0]``): bases of both sides
    combine in one form, through ``interpolate`` fields or ``b0 @ b1``."""

    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, facets=None, side=0, **kwargs):
        if facets is None:
            from .mesh import INTERIOR_FACETS
            facets = INTERIOR_FACETS
        super().__init__(mesh, elem, mapping=mapping, intorder=intorder, quadrature=quadrature, facets=facets,
                         side=side, **kwargs)


class EdgeBasis(AbstractBasis):
    """Integration over edges of a 3D mesh (scikit-fem's ``EdgeBasis``),
    e.g. along a path: ``edges`` is anything ``Mesh.normalize_edges``
    accepts, by default the edges of all paths. ``w.x``, ``w.h`` (the edge
    lengths) and ``w.t``, the unit tangent from ``edges[0]`` to ``edges[1]``
    (reversed where an oriented path runs the other way), are available in
    forms. Each edge is integrated in one of its elements, the one
    scikit-fem chooses."""

    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, edges=None, dofs=None, **kwargs):
        if mapping is not None or quadrature is not None or dofs is not None:
            raise NotImplementedError("mapping/quadrature/dofs arguments are not supported")
        if mesh.dim() != 3:
            raise ValueError("EdgeBasis requires a mesh with three-dimensional elements; use FacetBasis for the "
                             "edges of a two-dimensional mesh.")
        super().__init__(mesh, elem, intorder=intorder, _edges=edges, _edge=True)

    @staticmethod
    def _like(b, elem):
        return EdgeBasis(b.mesh, elem, intorder=b._intorder, edges=b._edges_spec)

    @property
    def eind(self):
        """The edges integrated over (oriented paths keep their ``ori``)."""
        return self._entity_list()

    @property
    def tangents(self):
        """Unit tangents, ``(gdim, nedges, nqp)``."""
        return self._geometry()["t"]


class CompositeBasis:
    """Bases with the same quadrature points used together in one form
    (scikit-fem's ``CompositeBasis``): ``b1 @ b2`` shares the DOF numbering
    (e.g. the two sides of the interior facets, ``InteriorFacetBasis(m, e,
    side=0) @ InteriorFacetBasis(m, e, side=1)``), ``b1 * b2`` stacks the
    numberings. Forms take one argument per basis and role, ``(u1, u2, v1,
    v2, w)``; ``w`` is that of the first basis. Each pair of bases is
    assembled separately and the results are summed (``@``) or placed in
    blocks (``*``)."""

    def __init__(self, *bases, equal_dofnum=False):
        for b in bases:
            if isinstance(b, CompositeBasis):
                raise NotImplementedError("nested composite bases are not supported")
            if isinstance(b.elem, ElementComposite):
                raise NotImplementedError("ElementComposite not supported.")
            if b.mesh is not bases[0].mesh:
                raise NotImplementedError("the bases of a composite basis must be on the same mesh")
        if equal_dofnum and any(b.elem.spec != bases[0].elem.spec for b in bases):
            raise ValueError("b1 @ b2 needs the same element on both bases")
        self.bases = tuple(bases)
        self.equal_dofnum = equal_dofnum

    @property
    def mesh(self):
        return self.bases[0].mesh

    @property
    def elem(self):
        return self.bases[0].elem

    @property
    def _is_facet(self):
        return self.bases[0]._is_facet

    @property
    def _kind(self):
        return self.bases[0]._kind

    @property
    def _qsig(self):
        return self.bases[0]._qsig

    @property
    def N(self):
        return self.bases[0].N if self.equal_dofnum else sum(b.N for b in self.bases)

    @property
    def Nbfun(self):
        return sum(b.Nbfun for b in self.bases)

    @property
    def nelems(self):
        return self.bases[0].nelems

    @property
    def nqp(self):
        return self.bases[0].nqp

    @property
    def X(self):
        return self.bases[0].X

    @property
    def W(self):
        return self.bases[0].W

    @property
    def dx(self):
        return self.bases[0].dx

    def default_parameters(self):
        return self.bases[0].default_parameters()

    def zeros(self):
        return np.zeros(self.N)

    def split_indices(self):
        if self.equal_dofnum:
            return [np.arange(self.N) for _ in self.bases]
        off = np.cumsum([0] + [b.N for b in self.bases])
        return [np.arange(off[i], off[i + 1]) for i in range(len(self.bases))]

    def split_bases(self):
        return list(self.bases)

    def split(self, x):
        x = np.asarray(x)
        return [(x[ix], b) for ix, b in zip(self.split_indices(), self.bases)]

    def interpolate(self, x):
        return tuple(b.interpolate(y) for y, b in self.split(x))

    def get_dofs(self, *args, **kwargs):
        raise NotImplementedError("get_dofs of a composite basis; use the DOFs of its bases")

    def __repr__(self):
        op = " @ " if self.equal_dofnum else " * "
        return "<" + op.join(repr(b) for b in self.bases) + ">"



class DofsView:
    """Lazy set of dofs of a set of facets, elements, nodes or (3D) edges
    (like scikit-fem's DofsView); ``kind`` is ``"facets"``, ``"elements"``,
    ``"nodes"`` or ``"edges"`` and ``spec`` anything ``Basis.get_dofs``
    accepts for it."""

    def __init__(self, basis, spec, names=None, kind="facets"):
        self.basis = basis
        self.spec = spec
        self.kind = kind
        self.names = names
        self._value = None

    @property
    def facets(self):
        return self.spec if self.kind == "facets" else None

    def all(self, names=None):
        if names is None:
            return DofsView(self.basis, self.spec, self.names, self.kind)
        if isinstance(names, str):
            names = [names]
        return DofsView(self.basis, self.spec, list(names), self.kind)

    def flatten(self):
        return self.all()

    def _lookup(self):
        b = self.basis
        m = b.mesh
        if self.kind == "facets":
            return b._core.facet_dofs([int(f) for f in m._resolve_facets(self.spec)])
        empty = []
        if self.kind == "nodes":
            ix = np.asarray(m.normalize_nodes(self.spec), dtype=np.int64).ravel()
            return b._core.entity_dofs([int(v) for v in ix], empty, empty, empty)
        if self.kind == "edges":
            e = np.asarray(m.normalize_edges(self.spec), dtype=np.int64).ravel()
            v = np.unique(m.edges[:, e])
            return b._core.entity_dofs([int(i) for i in v], [int(i) for i in e], empty, empty)
        e = np.asarray(m._resolve_elements(self.spec), dtype=np.int64).ravel()
        v = np.unique(m.t[:, e])
        ed = np.unique(m.t2e[:, e]) if m.dim() == 3 else []
        f = np.unique(m.t2f[:, e])
        return b._core.entity_dofs(*([int(i) for i in a] for a in (v, ed, f, e)))

    def evaluate(self):
        if self._value is None:
            b = self.basis
            g, loc = self._lookup()
            if self.names is not None:
                names = np.array(b._core.dofnames())
                keep = np.isin(names[loc], self.names) if len(loc) else np.zeros(0, bool)
                g = g[keep]
            self._value = np.sort(g)
        return self._value

    def __array__(self, dtype=None, copy=None):
        v = self.evaluate()
        return v if dtype is None else v.astype(dtype)

    def __len__(self):
        return len(self.evaluate())

    def __or__(self, other):
        from .lazy import LazyDofs
        return LazyDofs.union(self, other)

    def __repr__(self):
        state = "not evaluated" if self._value is None else f"{len(self._value)} dofs"
        return f"<DofsView on {self.kind} {self.spec!r} ({state})>"
