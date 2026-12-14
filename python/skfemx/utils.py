"""``skfem.utils`` names: solvers, condensation and the (deprecated in
scikit-fem) ``projection`` function."""

import warnings

import numpy as np

from .iterative import build_pc_diag, solver_iter_pcg
from .lazy import bmat, condense, enforce, solve

__all__ = ["solve", "condense", "enforce", "bmat", "projection", "solver_iter_pcg", "build_pc_diag"]


def projection(fun, basis_to=None, basis_from=None, diff=None, I=None, expand=False):
    """Perform an L2 projection (deprecated in scikit-fem, as here).

    Use :meth:`Basis.project` instead. Same signature and behaviour as
    ``skfem.utils.projection``: ``fun`` is a callable of the global
    coordinates, a ``LinearForm`` or a DOF vector of ``basis_from``
    (``diff``: project the derivative ``d/dx_diff`` instead)."""
    from .element import ElementVector
    from .forms import BilinearForm, LinearForm
    from .helpers import ddot, dot, grad

    warnings.warn("skfemx.projection is deprecated (as skfem.projection); use Basis.project instead, "
                  "e.g., basis.project(lambda x: x[0] ** 2).", DeprecationWarning, stacklevel=2)

    @BilinearForm
    def mass(u, v, w):
        if u.ndim == 0:
            return u * v
        if u.ndim == 1:
            return dot(u, v)
        return ddot(u, v)

    if isinstance(fun, LinearForm):
        funv = fun
    else:
        @LinearForm
        def funv(v, w):
            p = fun(w.x) * v
            return sum(p) if isinstance(basis_to.elem, ElementVector) else p

    @BilinearForm
    def deriv(u, v, w):
        return grad(u)[diff] * v

    M = mass.assemble(basis_to)
    if not isinstance(fun, np.ndarray):
        f = funv.assemble(basis_to)
    elif diff is not None:
        f = deriv.assemble(basis_from, basis_to) @ fun
    else:
        f = mass.assemble(basis_from, basis_to) @ fun
    if I is not None:
        return solve(*condense(M, f, I=I, expand=expand))
    return solve(M, f)
