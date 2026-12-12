"""Element classes with scikit-fem names."""


class Element:
    """Base class; ``spec`` is the string understood by the Rust core."""

    spec = None
    cell = None
    maxdeg = None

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


ElementTriP1 = _scalar("ElementTriP1", "TriP1", "tri", 1)
ElementTriP2 = _scalar("ElementTriP2", "TriP2", "tri", 2)
ElementQuad1 = _scalar("ElementQuad1", "QuadQ1", "quad", 2)
ElementQuad2 = _scalar("ElementQuad2", "QuadQ2", "quad", 4)
ElementTetP1 = _scalar("ElementTetP1", "TetP1", "tet", 1)
ElementTetP2 = _scalar("ElementTetP2", "TetP2", "tet", 2)
ElementHex1 = _scalar("ElementHex1", "HexQ1", "hex", 3)
ElementHex2 = _scalar("ElementHex2", "HexQ2", "hex", 6)


class ElementVector(Element):
    """Vector-valued element with one copy of ``elem`` per spatial dimension."""

    def __init__(self, elem, dim=None):
        if isinstance(elem, (ElementVector, ElementComposite)):
            raise ValueError("ElementVector takes a scalar element")
        cdim = 2 if elem.cell in ("tri", "quad") else 3
        if dim is not None and dim != cdim:
            raise ValueError("this prototype only supports dim equal to the mesh dimension")
        self.elem = elem
        self.cell = elem.cell
        self.maxdeg = elem.maxdeg
        self.spec = f"vector({elem.spec})"

    def __repr__(self):
        return f"ElementVector({self.elem!r})"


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
