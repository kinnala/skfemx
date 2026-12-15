"""Symmetric generalized eigenproblems ``A x = lambda M x`` (``A``
symmetric, ``M`` symmetric positive definite), solved in Rust: Lanczos in the
M-inner product with thick restart, on ``(A - sigma M)^-1 M`` (shift-invert,
``A - sigma M`` factored once) or ``M^-1 A`` without ``sigma``.

    L, X = solve(*condense(K, M, D=D), solver=solver_eigen_sym(k=6, sigma=0.0))

The defaults are ``sigma=10, k=5``, as in scikit-fem. Eigenvalues are
returned in increasing order with M-orthonormal eigenvectors (columns of
``X``); the sign of each eigenvector is fixed so that its largest component
is positive.
"""

import warnings

import numpy as np

_PARAMS = ("k", "sigma", "which", "mode", "ncv", "tol", "maxiter", "return_eigenvectors")


class EigenSolver:
    """Settings of an eigenvalue solve: ``k`` eigenpairs nearest ``sigma``
    (``which="LM"``), or without ``sigma`` (``sigma=None``) those of
    largest magnitude (``"LM"``) or value (``"LA"``). ``ncv``: Lanczos basis
    size (default ``max(2 k + 1, 20)``), ``tol``: relative residual of the
    eigenvalues (default 1e-13), ``maxiter``: restarts. ``factor``: the
    factorization of ``A - sigma M``, ``"lu"`` or ``"cholesky"``. ``last_info``
    holds ``{"converged", "factorization"}`` after a solve. Callable as
    scikit-fem's eigen solvers: ``solver(K, M, **kwargs) -> (L, X)``."""

    def __init__(self, name, factor="lu", **params):
        bad = [k for k in params if k not in _PARAMS]
        if bad:
            raise TypeError(f"{name}: unsupported arguments {', '.join(bad)} (supported: {', '.join(_PARAMS)})")
        self.name = name
        self.factor = factor
        self.params = {"sigma": 10, "k": 5, "which": "LM", **params}
        self.last_info = None

    def __repr__(self):
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in self.params.items())})"

    def __call__(self, K, M, **kwargs):
        from .lazy import as_lazy_matrix
        p = {**self.params, **kwargs}
        bad = [k for k in p if k not in _PARAMS]
        if bad:
            raise TypeError(f"{self.name}: unsupported arguments {', '.join(bad)}")
        if p.get("mode", "normal") != "normal":
            raise NotImplementedError("only mode='normal' (the shift-invert of A - sigma M) is supported")
        A, B = as_lazy_matrix(K).evaluate(), as_lazy_matrix(M).evaluate()
        sigma = p.get("sigma")
        L, X, ok, how = A.eigsh(B, int(p["k"]), None if sigma is None else float(sigma), str(p["which"]),
                                p.get("ncv"), p.get("tol"), p.get("maxiter"), self.factor)
        self.last_info = {"converged": ok, "factorization": how}
        if not ok:
            warnings.warn(f"{self.name}: the eigenvalues did not converge", RuntimeWarning, stacklevel=2)
        if p.get("return_eigenvectors", True) is False:
            return L
        return L, X


def solver_eigen_sym(**kwargs):
    """Symmetric generalized eigensolver, ``sigma=10, k=5`` by default.
    ``A - sigma M`` is factored with Cholesky; it is positive definite only
    when ``sigma`` is below the smallest eigenvalue, and otherwise LU is used
    (``last_info["factorization"]`` tells which)."""
    return EigenSolver("solver_eigen_sym", factor="cholesky", **kwargs)


def solver_eigen(**kwargs):
    """Generalized eigensolver with ``A - sigma M`` factored by LU, ``sigma=10,
    k=5`` by default. Only symmetric problems are supported (an unsymmetric
    ``A`` or ``M`` is an error); eigenvalues and eigenvectors are real."""
    return EigenSolver("solver_eigen", factor="lu", **kwargs)


def solve_eigen(A, M, x=None, I=None, solver=None, **kwargs):
    """``(L, X)`` of ``A x = lambda M x``; with ``x`` and ``I`` (from
    ``condense``) the eigenvectors are expanded to the full numbering, the
    condensed DOFs taking the values of ``x``."""
    from .lazy import as_lazy_dofs, evaluate
    if solver is None:
        solver = solver_eigen(**kwargs)
        kwargs = {}
    out = solver(A, M, **kwargs)
    if x is None or I is None:
        return out
    L, X = out
    Iv = np.asarray(evaluate(as_lazy_dofs(I)))
    xv = np.asarray(evaluate(x), dtype=np.float64)
    y = np.tile(xv[:, None], (1, X.shape[1]))
    y[Iv] = X
    return L, y
