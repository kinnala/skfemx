"""Iterative solvers run by skfemx's Rust core (threaded over matrix rows on
native builds, no scipy involved): conjugate gradients, GMRES(m) and
BiCGStab, with a diagonal (Jacobi) or incomplete LU preconditioner.

    x = solve(*condense(A, b, D=D), solver=solver_iter_pcg(rtol=1e-10))
    x = solve(*condense(A, b, D=D), solver=solver_iter_krylov("gmres", M=build_pc_ilu(A)))
    x = solve(*condense(A, b, D=D), solver="cg")

The names and keywords follow scikit-fem (``skfem.utils.solver_iter_pcg``,
``solver_iter_krylov``, ``build_pc_diag``, ``build_pc_ilu``). scikit-fem
passes a SciPy function as ``krylov=``: ``scipy.sparse.linalg.cg``,
``gmres`` and ``bicgstab`` run in Rust, any other (``minres``, ...) and
systems given as a SciPy ``LinearOperator`` are handed to SciPy.
"""

import warnings

import numpy as np

from . import _core

_RUST = ("cg", "gmres", "bicgstab")


class DiagonalPreconditioner:
    """The inverse diagonal of a matrix, as returned by
    :func:`build_pc_diag`: of ``A`` if given, otherwise of the matrix of
    the system that is solved."""

    def __init__(self, A=None):
        self.A = A

    def _rust(self):
        if self.A is None:
            return "diag"
        from .lazy import as_lazy_matrix
        return as_lazy_matrix(self.A).evaluate()

    def _scipy(self, n):
        import scipy.sparse as sp
        from .lazy import as_lazy_matrix
        A = as_lazy_matrix(self.A).to_scipy()
        return sp.diags(1.0 / A.diagonal())

    def __repr__(self):
        return "DiagonalPreconditioner()" if self.A is None else "DiagonalPreconditioner(A)"


class IluPreconditioner:
    """An incomplete LU factorization of a matrix (:func:`build_pc_ilu`),
    computed in Rust on first use. ILUT(``drop_tol``, ``fill_factor``), or
    ILU(0) (no fill outside the pattern of ``A``) when both are ``None``.
    Zero or tiny pivots are replaced by a small multiple of the largest entry
    of their row (``shifted`` counts them), so saddle-point matrices with a
    zero block can be factored."""

    def __init__(self, A, drop_tol=1e-4, fill_factor=20):
        self.A = A
        self.drop_tol, self.fill_factor = drop_tol, fill_factor
        self._f = None

    @property
    def factor(self):
        if self._f is None:
            from .lazy import as_lazy_matrix
            A = as_lazy_matrix(self.A).evaluate()
            if self.drop_tol is None and self.fill_factor is None:
                self._f = A.ilu()
            else:
                self._f = A.ilu(self.drop_tol if self.drop_tol is not None else 1e-4,
                                self.fill_factor if self.fill_factor is not None else 20.0)
        return self._f

    @property
    def shape(self):
        return (self.factor.n, self.factor.n)

    @property
    def nnz(self):
        """Entries of L and U."""
        return self.factor.nnz

    @property
    def shifted(self):
        return self.factor.shifted

    def solve(self, r):
        """``(L U)^-1 r``."""
        return self.factor.apply(np.ascontiguousarray(r, dtype=np.float64))

    matvec = solve

    def _rust(self):
        return self.factor

    def _scipy(self, n):
        from scipy.sparse.linalg import LinearOperator
        return LinearOperator((n, n), matvec=self.solve, dtype=np.float64)

    def __repr__(self):
        kind = "ILU(0)" if self.drop_tol is None and self.fill_factor is None else (
            f"ILUT(drop_tol={self.drop_tol}, fill_factor={self.fill_factor})")
        return f"IluPreconditioner({kind})"


def build_pc_diag(A=None):
    """Diagonal (Jacobi) preconditioner: the inverse diagonal of ``A``, or,
    without ``A``, of the matrix of the system that is solved."""
    return DiagonalPreconditioner(A)


def build_pc_ilu(A, drop_tol=1e-4, fill_factor=20):
    """Incomplete LU preconditioner of ``A``, as scikit-fem's: ILUT with
    entries below ``drop_tol`` times the norm of their row dropped and at
    most about ``fill_factor * nnz(A)`` entries in L and U; ILU(0) with
    ``drop_tol=None, fill_factor=None``. scikit-fem calls SciPy's ``spilu``
    (SuperLU, with a column ordering and pivoting): the factors differ, not
    the role."""
    return IluPreconditioner(A, drop_tol, fill_factor)


def _scipy_name(f):
    """The Rust method of a SciPy Krylov function, if any."""
    mod = getattr(f, "__module__", "") or ""
    name = getattr(f, "__name__", None)
    if mod.startswith("scipy.sparse.linalg") and name in _RUST:
        return name
    return None


class IterativeSolver:
    """Settings of an iterative solve, usable as ``solve(..., solver=...)``
    or as a scikit-fem style callable ``solver(A, b, **kwargs)``.

    ``method``: ``"cg"``, ``"gmres"`` or ``"bicgstab"`` (in Rust) or a
    SciPy-compatible function ``f(A, b, M=..., rtol=..., ...)``. ``M``: the
    preconditioner, ``"diag"`` (Jacobi of the system matrix, the default as
    in scikit-fem), ``None``, :func:`build_pc_diag`, :func:`build_pc_ilu`
    or, for SciPy functions, anything SciPy accepts. After a solve,
    ``last_info`` holds ``{"iterations", "residual", "converged"}`` (relative
    residual ||b - Ax|| / ||b||; for SciPy functions the residual is computed
    afterwards and ``iterations`` is ``None``)."""

    def __init__(self, method="cg", rtol=1e-8, atol=0.0, maxiter=None, M="diag", x0=None, verbose=False,
                 restart=20, **kwargs):
        name = method if isinstance(method, str) else _scipy_name(method)
        if isinstance(method, str) and method not in _RUST:
            raise ValueError(f"unknown Krylov method {method!r} (use 'cg', 'gmres', 'bicgstab' or a function)")
        if name is None and not callable(method):
            raise TypeError(f"krylov must be a method name or a function, got {method!r}")
        if name is not None and kwargs:
            raise TypeError(f"unexpected keyword arguments for {name}: {', '.join(kwargs)}")
        self.method = name if name is not None else method
        self.rtol, self.atol, self.maxiter, self.restart = float(rtol), float(atol), maxiter, int(restart)
        self.M, self.x0, self.verbose, self.kwargs = M, x0, verbose, kwargs
        self.last_info = None

    @property
    def _in_rust(self):
        return isinstance(self.method, str)

    def __repr__(self):
        m = self.method if self._in_rust else getattr(self.method, "__name__", repr(self.method))
        return f"IterativeSolver({m}, rtol={self.rtol:g}, atol={self.atol:g}, maxiter={self.maxiter}, M={self.M!r})"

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

    def _rust_pc(self, M):
        if M is None or (isinstance(M, str) and M == "diag"):
            return M
        if isinstance(M, (DiagonalPreconditioner, IluPreconditioner)):
            return M._rust()
        raise TypeError(f"preconditioner {M!r} cannot be used by skfemx's Krylov solvers; use 'diag', None, "
                        "build_pc_diag(A) or build_pc_ilu(A) (or a SciPy function as the method)")

    def _finish(self, its, res, ok):
        self.last_info = {"iterations": its, "residual": res, "converged": ok}
        name = self.method if self._in_rust else getattr(self.method, "__name__", "krylov")
        if self.verbose:
            print(f"{name}: {its} iterations, relative residual {res:.3e}" + ("" if ok else " (not converged)"))
        if not ok:
            within = "" if its is None else f" in {its} iterations"
            warnings.warn(f"{name} did not converge{within} (relative residual {res:.3e})", RuntimeWarning,
                          stacklevel=4)

    def _run(self, A, b, x0=None, **kwargs):
        """Solve with ``A`` a skfemx matrix (or, for SciPy functions, also a
        SciPy matrix or LinearOperator); ``kwargs`` override the settings
        (scikit-fem's solve-time keywords, e.g. ``M=``)."""
        M = kwargs.pop("M", self.M)
        rtol, atol = kwargs.pop("rtol", self.rtol), kwargs.pop("atol", self.atol)
        maxiter, restart = kwargs.pop("maxiter", self.maxiter), kwargs.pop("restart", self.restart)
        x0 = kwargs.pop("x0", x0)
        b = np.ascontiguousarray(b, dtype=np.float64)
        if self._in_rust and isinstance(A, _core.SparseMatrix):
            if kwargs:
                raise TypeError(f"unexpected keyword arguments: {', '.join(kwargs)}")
            x0 = None if x0 is None else np.ascontiguousarray(x0, dtype=np.float64)
            x, its, res, ok = A.krylov(self.method, b, x0, float(rtol), float(atol), maxiter, int(restart),
                                       self._rust_pc(M))
            self._finish(its, res, ok)
            return x
        return self._run_scipy(A, b, x0, M, rtol, atol, maxiter, restart, kwargs)

    def _run_scipy(self, A, b, x0, M, rtol, atol, maxiter, restart, kwargs):
        import scipy.sparse.linalg as spla
        f = self.method if not self._in_rust else getattr(spla, self.method)
        if isinstance(A, _core.SparseMatrix):
            from .lazy import as_lazy_matrix
            S = as_lazy_matrix(A).to_scipy()
        else:
            S = A
        n = S.shape[0]
        if isinstance(M, str) and M == "diag":
            if not hasattr(S, "diagonal"):
                raise TypeError("M='diag' needs a matrix; give the preconditioner of a LinearOperator explicitly")
            import scipy.sparse as sp
            M = sp.diags(1.0 / S.diagonal())
        elif isinstance(M, (DiagonalPreconditioner, IluPreconditioner)):
            M = M._scipy(n)
        # the settings that the function takes (minres has no atol, ...)
        params = {"rtol": rtol, "atol": atol, "maxiter": maxiter, "x0": x0, "restart": restart}
        try:
            import inspect
            accepted = set(inspect.signature(f).parameters)
        except (TypeError, ValueError):
            accepted = set(params)
        params = {k: v for k, v in params.items() if k in accepted and v is not None}
        params.update(self.kwargs)
        params.update(kwargs)
        x, info = f(S, b, M=M, **params)
        r = b - S @ x
        bn = np.linalg.norm(b)
        res = float(np.linalg.norm(r) / bn) if bn > 0 else 0.0
        self._finish(None, res, info == 0)
        return np.asarray(x)

    def __call__(self, A, b, **kwargs):
        """scikit-fem's callable interface: ``A`` a scipy sparse matrix, a
        skfemx matrix or, for SciPy functions, a ``LinearOperator``."""
        from .lazy import as_lazy_matrix
        if not self._in_rust and not _is_matrix(A):
            return self._run_scipy(A, np.asarray(b, dtype=np.float64), kwargs.pop("x0", self.x0),
                                   kwargs.pop("M", self.M), kwargs.pop("rtol", self.rtol),
                                   kwargs.pop("atol", self.atol), kwargs.pop("maxiter", self.maxiter),
                                   kwargs.pop("restart", self.restart), kwargs)
        Am = as_lazy_matrix(A).evaluate()
        return self._run(Am, b, self._initial_guess(Am.shape[0]), **kwargs)


def _is_matrix(A):
    from .lazy import LazyMatrix
    if isinstance(A, (LazyMatrix, _core.SparseMatrix)):
        return True
    try:
        import scipy.sparse as sp
        return sp.issparse(A)
    except ImportError:
        return False


def solver_iter_krylov(krylov="cg", verbose=False, **kwargs):
    """Krylov-subspace iterative solver (scikit-fem's ``solver_iter_krylov``).

    ``krylov``: ``"cg"`` (default), ``"gmres"`` or ``"bicgstab"``, run in
    Rust, or a SciPy function: ``scipy.sparse.linalg.cg``, ``gmres`` and
    ``bicgstab`` run in Rust as well, any other (``minres``, ...) in SciPy.
    Keywords: ``rtol``, ``atol``, ``maxiter`` (GMRES: restart cycles, as
    SciPy), ``M`` (preconditioner; default: the diagonal of the matrix, as
    scikit-fem), ``restart`` (GMRES, default 20), ``x0``; other keywords go
    to SciPy functions. GMRES with right preconditioning monitors the true
    residual. Stops when ||b - Ax|| <= max(rtol ||b||, atol).
    """
    return IterativeSolver(method=krylov, verbose=verbose, **kwargs)


def solver_iter_pcg(rtol=1e-8, atol=0.0, maxiter=None, M="diag", x0=None, verbose=False):
    """Conjugate gradients for symmetric positive definite systems.

    ``M``: ``"diag"`` (Jacobi, default), ``None`` (plain CG),
    ``build_pc_diag(A)`` or ``build_pc_ilu(A)``. ``x0``: initial guess in the
    numbering of the system that is solved (full-length vectors are
    restricted to the free dofs when used with ``condense``); by default
    ``solve(*condense(A, b, x=x, D=D), ...)`` starts from ``x`` on the free
    dofs. ``maxiter`` defaults to ``10 * n``. Stops when ||b - Ax|| <=
    max(rtol ||b||, atol).
    """
    return IterativeSolver("cg", rtol=rtol, atol=atol, maxiter=maxiter, M=M, x0=x0, verbose=verbose)
