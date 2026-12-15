"""Symmetric generalized eigenproblems ``A x = lambda M x`` (``A``
symmetric, ``M`` symmetric positive definite), solved in Rust: Lanczos in the
M-inner product with thick restart, on ``(A - sigma M)^-1 M`` (shift-invert,
one LU factorization) or ``M^-1 A`` without ``sigma``.

    L, X = solve(*condense(K, M, D=D), solver=solver_eigen_scipy_sym(k=6, sigma=0.0))

The names follow scikit-fem, whose solvers call SciPy's ARPACK
(``eigsh``/``eigs``) with the defaults ``sigma=10, k=5``. Eigenvalues are
returned in increasing order with M-orthonormal eigenvectors (columns of
``X``); the sign of each eigenvector is fixed so that its largest component
is positive (SciPy's depends on a random start vector).
"""

import warnings

import numpy as np

_PARAMS = ("k", "sigma", "which", "mode", "ncv", "tol", "maxiter", "return_eigenvectors")


class EigenSolver:
    """Settings of an eigenvalue solve: ``k`` eigenpairs nearest ``sigma``
    (``which="LM"``), or without ``sigma`` (``sigma=None``) those of
    largest magnitude (``"LM"``) or value (``"LA"``). ``ncv``: Lanczos basis
    size (default ``max(2 k + 1, 20)``), ``tol``: relative residual of the
    eigenvalues (default 1e-13), ``maxiter``: restarts. ``last_info`` holds
    ``{"converged"}`` after a solve. Callable as scikit-fem's eigen solvers:
    ``solver(K, M, **kwargs) -> (L, X)``."""

    def __init__(self, name, **params):
        bad = [k for k in params if k not in _PARAMS]
        if bad:
            raise TypeError(f"{name}: unsupported arguments {', '.join(bad)} (supported: {', '.join(_PARAMS)})")
        self.name = name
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
        L, X, ok = A.eigsh(B, int(p["k"]), None if sigma is None else float(sigma), str(p["which"]),
                           p.get("ncv"), p.get("tol"), p.get("maxiter"))
        self.last_info = {"converged": ok}
        if not ok:
            warnings.warn(f"{self.name}: the eigenvalues did not converge", RuntimeWarning, stacklevel=2)
        if p.get("return_eigenvectors", True) is False:
            return L
        return L, X


def solver_eigen_scipy_sym(**kwargs):
    """Symmetric generalized eigensolver (scikit-fem's name; skfemx's own
    Lanczos, no SciPy): ``sigma=10, k=5`` by default, as scikit-fem."""
    return EigenSolver("solver_eigen_scipy_sym", **kwargs)


def solver_eigen_scipy(**kwargs):
    """scikit-fem's general eigensolver (``eigs``). skfemx solves symmetric
    problems only (an unsymmetric ``A`` or ``M`` is an error) and returns
    real eigenvalues and eigenvectors where SciPy's ``eigs`` returns complex
    ones."""
    return EigenSolver("solver_eigen_scipy", **kwargs)


def solve_eigen(A, M, x=None, I=None, solver=None, **kwargs):
    """``(L, X)`` of ``A x = lambda M x``; with ``x`` and ``I`` (from
    ``condense``) the eigenvectors are expanded to the full numbering, the
    condensed DOFs taking the values of ``x``."""
    from .lazy import as_lazy_dofs, evaluate
    if solver is None:
        solver = solver_eigen_scipy(**kwargs)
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
