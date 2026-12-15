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


class _Piola(Element):
    """A vector-valued element mapped by a Piola transformation: H(div)
    (contravariant, ``div`` provided) or H(curl) (covariant, ``curl``
    provided). The basis is computed in the Rust core from the dual matrix
    of moment DOFs (normal or tangential moments on the edges and facets,
    vector-valued moments in the interior), oriented as in scikit-fem."""

    _name = None
    _hdiv = True
    _fixed = None
    #: the spec of scikit-fem's elements with explicit basis functions
    _spec = None

    def __init__(self, p=None):
        p = self._fixed if self._fixed is not None else p
        if p is None:
            raise TypeError(f"{type(self).__name__}() needs the degree p")
        p = int(p)
        if p < 1:
            raise ValueError("p < 1 not supported.")
        if p > 12:
            raise ValueError("degrees above 12 are not supported")
        self.p = p
        self.spec = self._spec or f"{self._name}({p})"
        self.maxdeg = self._maxdeg(p)
        self.provides = ("div",) if self._hdiv else ("curl",)

    @property
    def vdim(self):
        """Number of vector components (the dimension of the cell)."""
        return _CELL_DIM[self.cell]

    @property
    def dim(self):
        return _CELL_DIM[self.cell]

    def _maxdeg(self, p):
        return p

    def __repr__(self):
        if self._fixed is not None:
            return f"{type(self).__name__}()"
        return f"{type(self).__name__}({self.p})"


def _piola(name, family, cell, hdiv, doc, fixed=None, maxdeg=None, spec=None):
    attrs = {"_name": family, "cell": cell, "_hdiv": hdiv, "_fixed": fixed, "_spec": spec, "__doc__": doc}
    if maxdeg is not None:
        attrs["_maxdeg"] = lambda self, p: maxdeg(p)
    return type(name, (_Piola,), attrs)


_TENSOR_RT = {"quad": lambda p: 2 * p - 1, "hex": lambda p: 3 * p - 2}
_TENSOR_N = {"quad": lambda p: 2 * p - 1, "hex": lambda p: 3 * p - 1}

ElementTriRT = _piola("ElementTriRT", "TriRT", "tri", True,
                      "The Raviart-Thomas element of degree p on triangles; ``ElementTriRT(1)`` is the lowest "
                      "order. The DOFs are the moments of the normal component against the Legendre "
                      "polynomials of degree p - 1 on the edges and the moments against the vector-valued "
                      "polynomials of degree p - 2 in the interior (scikit-fem's).")
ElementTriBDM = _piola("ElementTriBDM", "TriBDM", "tri", True,
                       "The Brezzi-Douglas-Marini element of degree p on triangles (vector-valued polynomials of "
                       "degree p; scikit-fem's DOFs).")
ElementTetRT = _piola("ElementTetRT", "TetRT", "tet", True,
                      "The Raviart-Thomas element of degree p on tetrahedra; the face DOFs are the moments of the "
                      "normal component against the Dubiner polynomials of degree p - 1 (oriented by the global "
                      "vertex order of the face).")
ElementTetBDM = _piola("ElementTetBDM", "TetBDM", "tet", True,
                       "The Brezzi-Douglas-Marini element of degree p on tetrahedra.")
ElementQuadRT = _piola("ElementQuadRT", "QuadRT", "quad", True,
                       "The Raviart-Thomas element (RTCF) of degree p on quadrilaterals: Q_{p,p-1} x Q_{p-1,p}.",
                       maxdeg=_TENSOR_RT["quad"])
ElementHexRT = _piola("ElementHexRT", "HexRT", "hex", True,
                      "The Raviart-Thomas element (RTCF) of degree p on hexahedra.", maxdeg=_TENSOR_RT["hex"])
ElementTriN = _piola("ElementTriN", "TriN", "tri", False,
                     "The Nedelec element of the first kind and degree p on triangles (rotated Raviart-Thomas); "
                     "``ElementTriN(1)`` is the lowest order.")
ElementTetN = _piola("ElementTetN", "TetN", "tet", False,
                     "The Nedelec element of the first kind and degree p on tetrahedra: tangential moments on "
                     "the edges, moments of the two tangential components on the faces, vector-valued moments "
                     "in the interior (scikit-fem's ``ElementTetN2`` for p = 2).")
ElementTriNedelec2 = _piola("ElementTriNedelec2", "TriNedelec2", "tri", False,
                            "The Nedelec element of the second kind and degree p on triangles (vector-valued "
                            "polynomials of degree p).")
ElementTetNedelec2 = _piola("ElementTetNedelec2", "TetNedelec2", "tet", False,
                            "The Nedelec element of the second kind and degree p on tetrahedra.")
ElementQuadN = _piola("ElementQuadN", "QuadN", "quad", False,
                      "The Nedelec element (NCE) of degree p on quadrilaterals: Q_{p-1,p} x Q_{p,p-1}.",
                      maxdeg=_TENSOR_N["quad"])
ElementHexN = _piola("ElementHexN", "HexN", "hex", False,
                     "The Nedelec element (NCE) of degree p on hexahedra (scikit-fem's ``ElementHexN2`` for "
                     "p = 2).", maxdeg=_TENSOR_N["hex"])

# scikit-fem's names of fixed degree
ElementTriRT1 = _piola("ElementTriRT1", "TriRT", "tri", True, "The lowest order Raviart-Thomas element.", fixed=1)
ElementTetRT1 = _piola("ElementTetRT1", "TetRT", "tet", True, "The lowest order Raviart-Thomas element.", fixed=1, spec="TetRT1")
ElementQuadRT1 = _piola("ElementQuadRT1", "QuadRT", "quad", True, "The lowest order Raviart-Thomas element.",
                        fixed=1, maxdeg=_TENSOR_RT["quad"])
ElementHexRT1 = _piola("ElementHexRT1", "HexRT", "hex", True, "First-order Raviart-Thomas for cube.", fixed=1,
                       maxdeg=_TENSOR_RT["hex"], spec="HexRT1")
ElementTriN1 = _piola("ElementTriN1", "TriN", "tri", False, "The lowest order Nedelec element on a triangle.", fixed=1, spec="TriN1")
ElementTetN1 = _piola("ElementTetN1", "TetN", "tet", False, "The lowest order Nedelec element.", fixed=1)
ElementTetN2 = _piola("ElementTetN2", "TetN", "tet", False,
                      "The second order Nedelec element of the first kind.", fixed=2)
ElementQuadN1 = _piola("ElementQuadN1", "QuadN", "quad", False, "The lowest order Nedelec element.", fixed=1,
                       maxdeg=_TENSOR_N["quad"], spec="QuadN1")
ElementHexN1 = _piola("ElementHexN1", "HexN", "hex", False, "The lowest order Nedelec element.", fixed=1,
                      maxdeg=_TENSOR_N["hex"])
ElementHexN2 = _piola("ElementHexN2", "HexN", "hex", False,
                      "The second order Nedelec element of the first kind.", fixed=2, maxdeg=_TENSOR_N["hex"])
# scikit-fem's elements with explicit basis functions (other DOFs than the
# families above: projected formulas, oriented by their edge moments)
ElementTriRT2 = _piola("ElementTriRT2", "TriRT", "tri", True, "The quadratic Raviart-Thomas element (scikit-fem's "
                       "explicit basis).", fixed=2, spec="TriRT2")
ElementTriBDM1 = _piola("ElementTriBDM1", "TriBDM", "tri", True, "The lowest order Brezzi-Douglas-Marini element "
                        "(scikit-fem's explicit basis, nodal at two Gauss points per edge).", fixed=1, spec="TriBDM1",
                        maxdeg=lambda p: 2)
ElementTriN2 = _piola("ElementTriN2", "TriN", "tri", False, "The second order Nedelec element (scikit-fem's explicit "
                      "basis).", fixed=2, spec="TriN2")
ElementTriN3 = _piola("ElementTriN3", "TriN", "tri", False, "The third order Nedelec element (scikit-fem's explicit "
                      "basis).", fixed=3, spec="TriN3")
# scikit-fem's deprecated names of the lowest orders
ElementTriRT0 = ElementTriRT1
ElementTetRT0 = ElementTetRT1
ElementQuadRT0 = ElementQuadRT1
ElementTetN0 = ElementTetN1


class ElementDG(Element):
    """Turn a finite element discontinuous by cutting connectivity: every
    DOF becomes an interior DOF, with the names and the basis of the
    original element (no orientation of the entity DOFs)."""

    def __init__(self, elem):
        if isinstance(elem, (ElementVector, ElementComposite, ElementDG, _Piola)):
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
        if isinstance(elem, (ElementVector, ElementComposite, _Piola)):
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
