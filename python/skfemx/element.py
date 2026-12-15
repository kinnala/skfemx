"""Element classes with scikit-fem names.

The Lagrange elements up to degree 2 are evaluated in closed form; the
others (``ElementTriP3``, ``ElementTriP(p)``, Mini, Crouzeix-Raviart, ...)
are generic definitions in the Rust core: their basis functions are stored
as coefficients in an orthonormal polynomial set (Legendre products on
lines, quads and hexes, Dubiner polynomials on triangles and tetrahedra),
from the dual matrix of their DOFs or from scikit-fem's explicit formulas,
and agree with scikit-fem's to rounding. The DOFs of edges and facets that
depend on the order of the entity's vertices are oriented as in scikit-fem
(``skfem.element.element_transforms``).
"""


_CELL_DIM = {"line": 1, "tri": 2, "quad": 2, "tet": 3, "hex": 3}


class Element:
    """Base class; ``spec`` is the string understood by the Rust core."""

    spec = None
    cell = None
    maxdeg = None
    #: derivative kinds the element provides besides values and gradients
    #: (``"div"``, ``"curl"``: H(div)/H(curl) elements, none yet); for the
    #: others ``div`` and ``curl`` are formed from the gradient
    provides = ()

    @property
    def dim(self):
        """Dimension of the reference cell."""
        return _CELL_DIM[self.cell]

    def __mul__(self, other):
        return ElementComposite(self, other)

    def __eq__(self, other):
        return isinstance(other, Element) and self.spec == other.spec

    def __hash__(self):
        return hash(self.spec)

    def __repr__(self):
        return f"{type(self).__name__}()"


def _scalar(name, spec, cell, deg):
    cls = type(name, (Element,), {"spec": spec, "cell": cell, "maxdeg": deg})
    cls.__doc__ = f"Lagrange element {spec} on {cell} cells."
    return cls


ElementLineP0 = _scalar("ElementLineP0", "LineP0", "line", 0)
ElementLineP1 = _scalar("ElementLineP1", "LineP1", "line", 1)
ElementLineP2 = _scalar("ElementLineP2", "LineP2", "line", 2)
ElementTriP0 = _scalar("ElementTriP0", "TriP0", "tri", 0)
ElementQuad0 = _scalar("ElementQuad0", "QuadQ0", "quad", 0)
ElementTetP0 = _scalar("ElementTetP0", "TetP0", "tet", 0)
ElementHex0 = _scalar("ElementHex0", "HexQ0", "hex", 0)
ElementTriP1 = _scalar("ElementTriP1", "TriP1", "tri", 1)
ElementTriP2 = _scalar("ElementTriP2", "TriP2", "tri", 2)
ElementQuad1 = _scalar("ElementQuad1", "QuadQ1", "quad", 2)
ElementQuad2 = _scalar("ElementQuad2", "QuadQ2", "quad", 4)
ElementTetP1 = _scalar("ElementTetP1", "TetP1", "tet", 1)
ElementTetP2 = _scalar("ElementTetP2", "TetP2", "tet", 2)
ElementHex1 = _scalar("ElementHex1", "HexQ1", "hex", 3)
ElementHex2 = _scalar("ElementHex2", "HexQ2", "hex", 6)


def _generic(name, spec, cell, deg, doc):
    cls = type(name, (Element,), {"spec": spec, "cell": cell, "maxdeg": deg})
    cls.__doc__ = doc
    return cls


ElementTriP3 = _generic("ElementTriP3", "TriP3", "tri", 3, "Piecewise cubic element (nodal, scikit-fem's node order).")
ElementTriP4 = _generic("ElementTriP4", "TriP4", "tri", 4, "Piecewise quartic element (nodal, scikit-fem's node order).")
ElementTriP1B = _generic("ElementTriP1B", "TriMini", "tri", 3,
                         "The MINI element, i.e. piecewise linears with one bubble DOF (named 'NA').")
ElementTriMini = ElementTriP1B
ElementTetMini = _generic("ElementTetMini", "TetMini", "tet", 4,
                          "The MINI element, i.e. linear element with an additional bubble DOF (named 'NA').")
ElementLineMini = _generic("ElementLineMini", "LineMini", "line", 2,
                           "The MINI element, i.e. linear element with an additional bubble DOF (named 'NA').")
ElementTriCR = _generic("ElementTriCR", "TriCR", "tri", 1, "The nonconforming Crouzeix-Raviart element.")
ElementTetCR = _generic("ElementTetCR", "TetCR", "tet", 1, "The nonconforming Crouzeix-Raviart element.")
ElementTriP2B = _generic("ElementTriP2B", "TriCCR", "tri", 3,
                         "Quadratic triangular element with a cubic bubble (named 'NA').")
ElementTriCCR = ElementTriP2B
ElementTetCCR = _generic("ElementTetCCR", "TetCCR", "tet", 4, "Conforming Crouzeix-Raviart element.")
ElementLineBubble = _generic("ElementLineBubble", "LineBubble", "line", 2, "The quadratic bubble, i.e. a single interior DOF.")
ElementTriBubble = _generic("ElementTriBubble", "TriBubble", "tri", 3, "The cubic bubble, i.e. a single interior DOF.")
ElementTetBubble = _generic("ElementTetBubble", "TetBubble", "tet", 4, "The quartic bubble, i.e. a single interior DOF.")
ElementLineP1DG = _generic("ElementLineP1DG", "DG(LineP1)", "line", 1, "Discontinuous piecewise linear element.")
ElementTriP1DG = _generic("ElementTriP1DG", "DG(TriP1)", "tri", 1, "Discontinuous piecewise linear element.")
ElementQuad1DG = _generic("ElementQuad1DG", "DG(QuadQ1)", "quad", 2, "Discontinuous piecewise bilinear element.")
ElementHex1DG = _generic("ElementHex1DG", "DG(HexQ1)", "hex", 3, "Discontinuous piecewise trilinear element.")


class _Hierarchical(Element):
    """An element of degree ``p`` with a hierarchical basis."""

    _name = None

    def __init__(self, p):
        p = int(p)
        if p < 1:
            raise ValueError("p < 1 not supported.")
        if p > 20:
            raise ValueError("degrees above 20 are not supported")
        self.p = p
        self.spec = f"{self._name}({p})"
        self.maxdeg = self._maxdeg(p)

    @staticmethod
    def _maxdeg(p):
        return p

    def __repr__(self):
        return f"{type(self).__name__}({self.p})"


class ElementTriP(_Hierarchical):
    """Piecewise :math:`p`'th order element with scikit-fem's hierarchical
    basis: the barycentric coordinates, scaled integrated Legendre
    polynomials on the edges and Jacobi-weighted interior functions. Only
    the vertex DOFs are nodal; the edge DOFs are the moments of the
    derivative along the edge, oriented by the global vertex order."""

    _name = "TriP"
    cell = "tri"


class ElementTetP(_Hierarchical):
    """Piecewise :math:`p`'th order element with scikit-fem's hierarchical
    basis; the face DOFs are the coefficients of the face functions in the
    trace, defined using the global order of the face's vertices."""

    _name = "TetP"
    cell = "tet"


class ElementLinePp(_Hierarchical):
    """Piecewise :math:`p`'th order element (integrated Legendre
    polynomials in the interior)."""

    _name = "LinePp"
    cell = "line"


class ElementQuadP(_Hierarchical):
    """Piecewise :math:`p`'th order element on quadrilaterals: products of
    the ``ElementLinePp`` functions (scikit-fem's ``maxdeg = p ** 2``)."""

    _name = "QuadP"
    cell = "quad"

    @staticmethod
    def _maxdeg(p):
        return p ** 2


class ElementHexP(_Hierarchical):
    """Piecewise :math:`p`'th order element on hexahedra (an skfemx
    extension; scikit-fem has none): trilinear vertex functions and
    products of the ``ElementLinePp`` functions on the edges, faces and in
    the interior, the face DOFs oriented by the global vertex order."""

    _name = "HexP"
    cell = "hex"

    @staticmethod
    def _maxdeg(p):
        return 3 * p


class ElementDG(Element):
    """Turn a finite element discontinuous by cutting connectivity: every
    DOF becomes an interior DOF, with the names and the basis of the
    original element (no orientation of the entity DOFs)."""

    def __init__(self, elem):
        if isinstance(elem, (ElementVector, ElementComposite, ElementDG)):
            raise ValueError("ElementDG takes a scalar element")
        self.elem = elem
        self.cell = elem.cell
        self.maxdeg = elem.maxdeg
        self.spec = f"DG({elem.spec})"

    def __repr__(self):
        return f"ElementDG({self.elem!r})"


class ElementVector(Element):
    """Vector-valued element with ``dim`` copies of ``elem``; ``dim``
    defaults to the dimension of the element's cell, as in scikit-fem (pass
    e.g. ``dim=3`` for displacements of trusses and shells in 3D)."""

    def __init__(self, elem, dim=None):
        if isinstance(elem, (ElementVector, ElementComposite)):
            raise ValueError("ElementVector takes a scalar element")
        cdim = _CELL_DIM[elem.cell]
        dim = cdim if dim is None else int(dim)
        if dim not in (1, 2, 3):
            raise ValueError("ElementVector: dim must be 1, 2 or 3")
        self.elem = elem
        self.cell = elem.cell
        self.maxdeg = elem.maxdeg
        self.vdim = dim
        self.spec = f"vector({elem.spec})" if dim == cdim else f"vector({elem.spec},{dim})"

    @property
    def dim(self):
        """Number of vector components (scikit-fem's ``ElementVector.dim``)."""
        return self.vdim

    def __repr__(self):
        cdim = _CELL_DIM[self.cell]
        return f"ElementVector({self.elem!r})" if self.vdim == cdim else f"ElementVector({self.elem!r}, {self.vdim})"


class ElementComposite(Element):
    """Mixed element; forms receive one trial and one test argument per
    component, e.g. ``def a(u, p, v, q, w)``."""

    def __init__(self, *elems):
        flat = []
        for e in elems:
            if isinstance(e, ElementComposite):
                flat.extend(e.elems)
            else:
                flat.append(e)
        if len({e.cell for e in flat}) != 1:
            raise ValueError("all components must share the cell type")
        self.elems = flat
        self.cell = flat[0].cell
        self.maxdeg = max(e.maxdeg for e in flat)
        self.spec = "composite(" + ",".join(e.spec for e in flat) + ")"

    def __repr__(self):
        return "ElementComposite(" + ", ".join(repr(e) for e in self.elems) + ")"
