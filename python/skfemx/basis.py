"""Lazy bases (CellBasis/Basis and FacetBasis) and degree-of-freedom views."""

import numpy as np

from . import _core
from .element import Element, ElementComposite, ElementVector
from .expr import FunctionExpr


class AbstractBasis:
    def __init__(self, mesh, elem, intorder=None, facets=None, _facet=False, side=0):
        if not isinstance(elem, Element):
            raise TypeError("elem must be an skfemx element")
        if elem.cell != mesh._kind:
            raise ValueError(f"{elem!r} is not defined on {type(mesh).__name__} cells")
        self.mesh = mesh
        self.elem = elem
        self._intorder = intorder
        self._facets_spec = facets
        self._is_facet = _facet
        self._side = int(side)
        self._rs = None

    # -- laziness -----------------------------------------------------------
    @property
    def _core(self):
        """The Rust basis (dof numbering + quadrature); built on first use."""
        if self._rs is None:
            facets = None
            if self._is_facet:
                facets = [int(f) for f in self.mesh._resolve_facets(self._facets_spec)]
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
    def element_dofs(self):
        return self._core.element_dofs()

    @property
    def doflocs(self):
        return self._core.doflocs()

    def zeros(self):
        return np.zeros(self.N)

    def dofnames(self):
        return self._core.dofnames()

    # -- dofs -----------------------------------------------------------------
    def get_dofs(self, facets=None, elements=None, *, skip=None):
        """Dofs on facets: ``None`` = whole boundary, a boundary name (see
        ``Mesh.with_boundaries``), a predicate of facet midpoints or indices."""
        if elements is not None:
            raise NotImplementedError("get_dofs(elements=...) is not supported")
        view = DofsView(self, facets)
        if skip is not None:
            skip = [skip] if isinstance(skip, str) else list(skip)
            return view.all([n for n in set(self._local_names()) if n not in skip])
        return view

    def _local_names(self):
        return self._core.dofnames()

    # -- fields ---------------------------------------------------------------
    def interpolate(self, x):
        """Lazy interpolation of a dof vector, to be passed to ``assemble``."""
        if isinstance(x, np.ndarray):
            x = x.copy()
        return FieldSpec(self, x)

    def _components(self):
        """[(is_vector, vdim, spec)] without materialising the mesh."""
        elems = self.elem.elems if isinstance(self.elem, ElementComposite) else [self.elem]
        out = []
        for e in elems:
            vec = isinstance(e, ElementVector)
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

    # -- visualization --------------------------------------------------------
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
        kind = "FacetBasis" if self._is_facet else "CellBasis"
        return f"<{kind}({type(self.mesh).__name__}, {self.elem!r})>"


class CellBasis(AbstractBasis):
    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, elements=None, **kwargs):
        if mapping is not None or quadrature is not None or elements is not None:
            raise NotImplementedError("mapping/quadrature/elements arguments are not supported")
        super().__init__(mesh, elem, intorder=intorder)

    @staticmethod
    def _like(b, elem):
        return CellBasis(b.mesh, elem, intorder=b._intorder)


Basis = CellBasis


class FacetBasis(AbstractBasis):
    """Integration over facets: the boundary by default, or the given
    facets. ``side=1`` takes the traces from the second element of interior
    facets (``f2t[1]``). On curves the facets are the end points (``w.n``
    is the outward unit tangent), on surfaces in 3D the boundary edges
    (``w.n`` is the outward conormal, tangent to the surface)."""

    def __init__(self, mesh, elem, mapping=None, intorder=None, quadrature=None, facets=None, side=0, **kwargs):
        if mapping is not None or quadrature is not None:
            raise NotImplementedError("mapping/quadrature arguments are not supported")
        super().__init__(mesh, elem, intorder=intorder, facets=facets, _facet=True, side=side)

    @staticmethod
    def _like(b, elem):
        return FacetBasis(b.mesh, elem, intorder=b._intorder, facets=b._facets_spec, side=b._side)

    @property
    def normals(self):
        """Outward unit normals, ``(gdim, nfacets, nqp)`` as in scikit-fem."""
        return np.ascontiguousarray(np.transpose(self._core.facet_normals()[0], (2, 0, 1)))

    def facet_orientation(self):
        """Global orientation sign of each facet at each point, ``(nfacets,
        nqp)``: ``sign * n`` is the same normal from both sides of a facet
        (scikit-fem's ``entity_normal`` of the vertices sorted by global
        index; on the points of 1D meshes the direction of increasing
        reference coordinate of the curve)."""
        return self._core.facet_normals()[1]



class FieldSpec:
    """A dof vector to be interpolated on a basis at assembly time."""

    def __init__(self, basis, x):
        self.basis = basis
        self.x = x

    def values(self):
        from .lazy import evaluate
        x = np.ascontiguousarray(evaluate(self.x), dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("fields must be 1D dof vectors")
        return x


class DofsView:
    """Lazy set of dofs on a set of facets (like skfem's DofsView)."""

    def __init__(self, basis, facets, names=None):
        self.basis = basis
        self.facets = facets
        self.names = names
        self._value = None

    def all(self, names=None):
        if names is None:
            return DofsView(self.basis, self.facets, self.names)
        if isinstance(names, str):
            names = [names]
        return DofsView(self.basis, self.facets, list(names))

    def flatten(self):
        return self.all()

    def evaluate(self):
        if self._value is None:
            b = self.basis
            facets = [int(f) for f in b.mesh._resolve_facets(self.facets)]
            g, loc = b._core.facet_dofs(facets)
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
        return f"<DofsView on {self.facets!r} ({state})>"
