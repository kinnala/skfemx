"""skfemx: a scikit-fem-like finite element package with a Rust core.

Meshes, bases, assembly and solves are lazy: building a mesh, a basis, or
calling ``asm``/``condense`` only records what to do. The work (assembly and
the sparse direct solve) happens in Rust when ``solve`` is called or a result
is explicitly requested.
"""

from . import _core, helpers
from .basis import Basis, CellBasis, DofsView, FacetBasis
from .element import (
    Element, ElementComposite, ElementHex1, ElementHex2, ElementQuad1, ElementQuad2,
    ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2, ElementVector,
)
from .forms import BilinearForm, Functional, LinearForm, NonlinearForm
# the form helpers, also at the top level (skfemx.helpers stays for
# scikit-fem style imports); the one-letter alias ``d`` is left out
from .helpers import (
    curl, cross, dd, ddot, det, div, dot, eye, grad, hessian, identity, inv, laplacian, mag, mul, prod,
    sym_grad, trace, transpose,
)
from .iterative import IterativeSolver, build_pc_diag, solver_iter_pcg
from .lazy import asm, bmat, concatenate, condense, enforce, evaluate, solve
from .mesh import Mesh, MeshHex, MeshHex1, MeshQuad, MeshQuad1, MeshTet, MeshTet1, MeshTri, MeshTri1

__version__ = "0.1.0"

__all__ = [
    "Mesh", "MeshTri", "MeshTri1", "MeshQuad", "MeshQuad1", "MeshTet", "MeshTet1", "MeshHex", "MeshHex1",
    "Element", "ElementTriP1", "ElementTriP2", "ElementQuad1", "ElementQuad2", "ElementTetP1",
    "ElementTetP2", "ElementHex1", "ElementHex2", "ElementVector", "ElementComposite",
    "Basis", "CellBasis", "FacetBasis", "DofsView",
    "BilinearForm", "LinearForm", "Functional", "NonlinearForm",
    "asm", "bmat", "concatenate", "condense", "enforce", "evaluate", "solve", "helpers",
    "solver_iter_pcg", "build_pc_diag", "IterativeSolver",
    "grad", "div", "curl", "sym_grad", "dot", "ddot", "mul", "prod", "trace", "transpose", "eye",
    "identity", "det", "inv", "cross", "mag", "dd", "hessian", "laplacian",
]
