"""Element classes with scikit-fem names."""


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
