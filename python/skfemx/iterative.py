"""Iterative solvers: conjugate gradients with a diagonal (Jacobi)
preconditioner, run by skfemx's Rust core (threaded over matrix rows on
native builds, no scipy involved).

    x = solve(*condense(A, b, D=D), solver=solver_iter_pcg(rtol=1e-10))
    x = solve(*condense(A, b, D=D), solver="cg")

The names follow scikit-fem (``skfem.utils.solver_iter_pcg`` and
``build_pc_diag``).
"""

import warnings

import numpy as np

from . import _core


class DiagonalPreconditioner:
    """Marker for the Jacobi preconditioner, as returned by
    :func:`build_pc_diag`; skfemx forms the inverse diagonal itself."""

    def __repr__(self):
        return "DiagonalPreconditioner()"


def build_pc_diag(A=None):
    """Diagonal (Jacobi) preconditioner, for scikit-fem style code:
    ``solver_iter_pcg(pc=build_pc_diag(A))``. ``A`` is not needed and only
    accepted for compatibility."""
    return DiagonalPreconditioner()


class IterativeSolver:
    """Settings of a conjugate gradient solve, usable as ``solve(...,
    solver=...)`` or as a scikit-fem style callable ``solver(A, b)`` on a
    scipy matrix. After a solve, ``last_info`` holds ``{"iterations",
    "residual", "converged"}`` (relative residual ||b - Ax|| / ||b||)."""

    def __init__(self, rtol=1e-8, atol=0.0, maxiter=None, pc="diag", x0=None, verbose=False):
        if not (pc is None or pc == "diag" or isinstance(pc, DiagonalPreconditioner)):
            raise ValueError(f"unknown preconditioner {pc!r} (use 'diag', None or build_pc_diag(A))")
        self.rtol, self.atol, self.maxiter = float(rtol), float(atol), maxiter
        self.pc, self.x0, self.verbose = pc, x0, verbose
        self.last_info = None

    @property
    def jacobi(self):
        return self.pc is not None

    def __repr__(self):
        return f"solver_iter_pcg(rtol={self.rtol:g}, atol={self.atol:g}, maxiter={self.maxiter}, pc={self.pc!r})"

    def _initial_guess(self, n, x=None, I=None):
        """``x0`` (restricted with ``I`` if it has full length), else ``x[I]``
        for the condensed form ``solve(A, b, x, I)``, else zeros."""
        from .lazy import as_lazy_dofs, evaluate
        x0 = self.x0
        Iv = None if I is None else np.asarray(evaluate(as_lazy_dofs(I)))
        if x0 is None and x is not None and Iv is not None:
            x0 = evaluate(x)
        if x0 is None:
            return None
        x0 = np.asarray(evaluate(x0), dtype=np.float64)
        if Iv is not None and len(x0) != n and len(x0) > n:
            x0 = x0[Iv]
        if len(x0) != n:
            raise ValueError(f"initial guess of length {len(x0)} for a system with {n} unknowns")
        return np.ascontiguousarray(x0)

    def _run(self, M, b, x0=None):
        b = np.ascontiguousarray(b, dtype=np.float64)
        x, its, res, ok = M.cg(b, x0, self.rtol, self.atol, self.maxiter, self.jacobi)
        self.last_info = {"iterations": its, "residual": res, "converged": ok}
        if self.verbose:
            print(f"cg: {its} iterations, relative residual {res:.3e}" + ("" if ok else " (not converged)"))
        if not ok:
            warnings.warn(f"cg did not converge in {its} iterations (relative residual {res:.3e})",
                          RuntimeWarning, stacklevel=3)
        return x

    def __call__(self, A, b):
        """scikit-fem's callable interface: ``A`` a scipy sparse matrix (or a
        skfemx matrix), ``b`` a vector; converted once, solved in Rust."""
        from .lazy import as_lazy_matrix
        M = as_lazy_matrix(A).evaluate()
        return self._run(M, b, self._initial_guess(M.shape[0]))


def solver_iter_pcg(rtol=1e-8, atol=0.0, maxiter=None, pc="diag", x0=None, verbose=False):
    """Conjugate gradient solver for symmetric positive definite systems.

    ``pc``: ``"diag"`` (Jacobi, default), ``None`` (plain CG) or
    ``build_pc_diag(A)``. ``x0``: initial guess in the numbering of the
    system that is solved (full-length vectors are restricted to the free
    dofs when used with ``condense``); by default ``solve(*condense(A, b,
    x=x, D=D), ...)`` starts from ``x`` on the free dofs. ``maxiter``
    defaults to ``10 * n``. Stops when ||b - Ax|| <= max(rtol ||b||, atol).
    """
    return IterativeSolver(rtol=rtol, atol=atol, maxiter=maxiter, pc=pc, x0=x0, verbose=verbose)
