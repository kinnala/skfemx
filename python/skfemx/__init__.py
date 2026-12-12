"""skfemx: a scikit-fem-like finite element package with a Rust core.

Meshes, bases, assembly and solves are lazy: building a mesh, a basis, or
calling ``asm``/``condense`` only records what to do. The work happens in Rust
(assembly) and faer (sparse direct solve) when ``solve`` is called or a result
is explicitly requested.
"""

from . import _core, helpers, autodiff
from .basis import Basis, BoundaryFacetBasis, CellBasis, DofsView, FacetBasis, InteriorBasis
from .element import (
    Element, ElementComposite, ElementHex1, ElementHex2, ElementQuad1, ElementQuad2,
    ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2, ElementVector,
)
from .forms import BilinearForm, Functional, LinearForm, NonlinearForm
from .lazy import asm, bmat, concatenate, condense, enforce, evaluate, solve
from .mesh import Mesh, MeshHex, MeshHex1, MeshQuad, MeshQuad1, MeshTet, MeshTet1, MeshTri, MeshTri1

__version__ = "0.1.0"

__all__ = [
    "Mesh", "MeshTri", "MeshTri1", "MeshQuad", "MeshQuad1", "MeshTet", "MeshTet1", "MeshHex", "MeshHex1",
    "Element", "ElementTriP1", "ElementTriP2", "ElementQuad1", "ElementQuad2", "ElementTetP1",
    "ElementTetP2", "ElementHex1", "ElementHex2", "ElementVector", "ElementComposite",
    "Basis", "CellBasis", "InteriorBasis", "FacetBasis", "BoundaryFacetBasis", "DofsView",
    "BilinearForm", "LinearForm", "Functional", "NonlinearForm",
    "asm", "bmat", "concatenate", "condense", "enforce", "evaluate", "solve", "helpers",
]
