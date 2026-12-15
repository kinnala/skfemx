"""skfemx: a scikit-fem-like finite element package with a Rust core.

Meshes, bases, assembly and solves are lazy: building a mesh, a basis, or
calling ``form.assemble``/``condense`` only records what to do. The work (assembly and
the sparse direct solve) happens in Rust when ``solve`` is called or a result
is explicitly requested.
"""

from . import _core, helpers
from .basis import Basis, CellBasis, DofsView, EdgeBasis, FacetBasis, InteriorFacetBasis
from .element import (
    Element, ElementComposite, ElementHex0, ElementHex1, ElementHex2, ElementLineP0, ElementLineP1,
    ElementLineP2, ElementQuad0, ElementQuad1, ElementQuad2, ElementTetP0, ElementTetP1, ElementTetP2,
    ElementTriP0, ElementTriP1, ElementTriP2, ElementVector,
    ElementTriP3, ElementTriP4, ElementTriP, ElementTetP, ElementLinePp, ElementQuadP, ElementHexP,
    ElementDG, ElementLineP1DG, ElementTriP1DG, ElementQuad1DG, ElementHex1DG,
    ElementTriP1B, ElementTriMini, ElementTetMini, ElementLineMini, ElementTriCR, ElementTetCR,
    ElementTriP2B, ElementTriCCR, ElementTetCCR, ElementLineBubble, ElementTriBubble, ElementTetBubble,
    ElementTriRT, ElementTriBDM, ElementTetRT, ElementTetBDM, ElementQuadRT, ElementHexRT, ElementTriN, ElementTetN, ElementTriNedelec2,
    ElementTetNedelec2, ElementQuadN, ElementHexN, ElementTriRT1, ElementTetRT1, ElementQuadRT1, ElementHexRT1, ElementTriN1, ElementTetN1,
    ElementTetN2, ElementQuadN1, ElementHexN1, ElementHexN2, ElementTriRT0, ElementTetRT0, ElementQuadRT0, ElementTetN0, ElementTriRT2, ElementTriBDM1, ElementTriN2, ElementTriN3,
)
from .fields import Field, QuadratureField
from .forms import BilinearForm, Functional, LinearForm, NonlinearForm
# the form helpers, also at the top level (skfemx.helpers stays for
# scikit-fem style imports); the one-letter alias ``d`` is left out
from .helpers import (
    curl, cross, dd, ddot, dddot, ddddot, det, div, dot, eye, grad, hessian, identity, inner, inv, laplacian, mag,
    mul, prod, sym_grad, trace, transpose,
)
from .eigen import solve_eigen, solver_eigen, solver_eigen_sym
from .iterative import IterativeSolver, build_pc_diag, build_pc_ilu, solver_iter_krylov, solver_iter_pcg
from .lazy import bmat, concatenate, condense, enforce, evaluate, solve
from .utils import adaptive_theta
from .mesh import (
    Mesh, MeshHex, MeshHex1, MeshHex2, MeshLine, MeshLine1, MeshQuad, MeshQuad1, MeshQuad2, MeshTet, MeshTet1,
    MeshTet2, MeshTri, MeshTri1, MeshTri2,
)

__version__ = "0.1.0"

__all__ = [
    "Mesh", "MeshTri", "MeshTri1", "MeshQuad", "MeshQuad1", "MeshTet", "MeshTet1", "MeshHex", "MeshHex1",
    "MeshLine", "MeshLine1", "MeshTri2", "MeshQuad2", "MeshTet2", "MeshHex2",
    "Element", "ElementTriP1", "ElementTriP2", "ElementQuad1", "ElementQuad2", "ElementTetP1",
    "ElementTetP2", "ElementHex1", "ElementHex2", "ElementVector", "ElementComposite",
    "ElementLineP0", "ElementLineP1", "ElementLineP2", "ElementTriP0", "ElementQuad0", "ElementTetP0",
    "ElementHex0", "ElementTriP3", "ElementTriP4", "ElementTriP", "ElementTetP", "ElementLinePp",
    "ElementQuadP", "ElementHexP", "ElementDG", "ElementLineP1DG", "ElementTriP1DG", "ElementQuad1DG",
    "ElementHex1DG", "ElementTriP1B", "ElementTriMini", "ElementTetMini", "ElementLineMini",
    "ElementTriCR", "ElementTetCR", "ElementTriP2B", "ElementTriCCR", "ElementTetCCR",
    "ElementLineBubble", "ElementTriBubble", "ElementTetBubble",
    "ElementTriRT", "ElementTriBDM", "ElementTetRT", "ElementTetBDM", "ElementQuadRT", "ElementHexRT", "ElementTriN", "ElementTetN", "ElementTriNedelec2", "ElementTetNedelec2", "ElementQuadN", "ElementHexN", "ElementTriRT1", "ElementTetRT1", "ElementQuadRT1", "ElementHexRT1", "ElementTriN1", "ElementTetN1", "ElementTetN2", "ElementQuadN1", "ElementHexN1", "ElementHexN2", "ElementTriRT0", "ElementTetRT0", "ElementQuadRT0", "ElementTetN0", "ElementTriRT2", "ElementTriBDM1", "ElementTriN2", "ElementTriN3",
    "Basis", "CellBasis", "FacetBasis", "InteriorFacetBasis", "EdgeBasis", "DofsView", "Field", "QuadratureField",
    "BilinearForm", "LinearForm", "Functional", "NonlinearForm",
    "bmat", "concatenate", "condense", "enforce", "evaluate", "solve", "helpers",
    "solver_iter_pcg", "solver_iter_krylov", "build_pc_diag", "build_pc_ilu", "IterativeSolver", "adaptive_theta",
    "solve_eigen", "solver_eigen", "solver_eigen_sym",
    "grad", "div", "curl", "sym_grad", "dot", "ddot", "dddot", "ddddot", "mul", "prod", "trace", "transpose", "eye",
    "identity", "det", "inv", "cross", "mag", "dd", "hessian", "laplacian", "inner",
]
