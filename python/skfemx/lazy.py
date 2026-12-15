"""Lazy matrices, vectors and dof sets, plus condense/solve/bmat.

Nothing is assembled when these objects are built. ``solve`` (or an explicit
``.evaluate()`` / conversion to numpy or scipy) walks the graph, assembles in
Rust and caches each node's result so shared sub-expressions are assembled once.
"""

import numbers

import numpy as np

from . import _core
from .basis import DofsView


class Lazy:
    _value = None
    _done = False

    def evaluate(self):
        if not self._done:
            self._value = self._compute()
            self._done = True
        return self._value

    @property
    def is_evaluated(self):
        return self._done

    def _describe(self):
        return type(self).__name__

    def __repr__(self):
        state = "evaluated" if self._done else "not evaluated"
        return f"<{type(self).__name__}: {self._describe()} ({state})>"


def evaluate(x):
    """Evaluate a lazy object (pass-through for anything else)."""
    if isinstance(x, (Lazy, DofsView)) or (not isinstance(x, np.ndarray) and callable(getattr(x, "evaluate", None))):
        return x.evaluate()
    return x


# ---------------------------------------------------------------- matrices --

class LazyMatrix(Lazy):
    """A sparse matrix that is assembled on demand (``evaluate()`` returns
    the Rust-backed ``_core.SparseMatrix``)."""

    def __add__(self, other):
        if not isinstance(other, LazyMatrix):
            return NotImplemented
        return MatrixSum(self, other, 1.0, 1.0)

    def __sub__(self, other):
        if not isinstance(other, LazyMatrix):
            return NotImplemented
        return MatrixSum(self, other, 1.0, -1.0)

    def __mul__(self, c):
        if not isinstance(c, numbers.Number):
            return NotImplemented
        return MatrixScale(self, float(c))

    __rmul__ = __mul__

    def __truediv__(self, c):
        return self * (1.0 / c)

    def __neg__(self):
        return MatrixScale(self, -1.0)

    @property
    def T(self):
        return MatrixTranspose(self)

    def transpose(self):
        return self.T

    def __matmul__(self, x):
        return MatVec(self, x)

    def dot(self, x):
        return MatVec(self, x)

    @property
    def shape(self):
        return self.evaluate().shape

    @property
    def nnz(self):
        return self.evaluate().nnz

    def toarray(self):
        return self.evaluate().toarray()

    todense = toarray

    def to_scipy(self, format="csr"):
        """scipy.sparse matrix (CSR by default, built from skfemx's own CSR
        arrays without a format conversion; other formats via ``asformat``)."""
        import scipy.sparse as sp
        m = self.evaluate()
        data, indices, indptr = m.csr()
        A = sp.csr_matrix((data, indices, indptr), shape=m.shape)
        # skfemx keeps rows sorted and duplicate-free
        A.has_sorted_indices = True
        A.has_canonical_format = True
        return A if format == "csr" else A.asformat(format)

    def tocsr(self):
        return self.to_scipy("csr")


class AssembledMatrix(LazyMatrix):
    def __init__(self, form, ubasis, vbasis, kwargs, cache=False):
        self.form, self.ubasis, self.vbasis, self.kwargs, self.cache = form, ubasis, vbasis, kwargs, cache

    def _compute(self):
        return self.form._run(self.ubasis, self.vbasis, self.kwargs, self.cache)

    def _describe(self):
        return f"{self.form.__name__} on {self.vbasis!r}"


class NonlinearPart(Lazy):
    """Jacobian (part 0, a LazyMatrix) or right-hand side -F(x) (part 1)."""

    def __new__(cls, form, basis, x, kwargs, cache, part):
        obj = object.__new__(_NonlinearJacobian if part == 0 else _NonlinearRHS)
        obj.form, obj.basis, obj.x, obj.kwargs, obj.cache, obj.part = form, basis, x, kwargs, cache, part
        return obj

    def _compute(self):
        return self.form._run(self.basis, self.x, self.kwargs, self.cache, self.part)

    def _describe(self):
        what = "jacobian" if self.part == 0 else "-residual"
        return f"{what} of {self.form.__name__} on {self.basis!r}"


class SparseLiteral(LazyMatrix):
    """A scipy sparse matrix or a _core.SparseMatrix inside a lazy graph."""

    def __init__(self, m):
        self.m = m

    def _compute(self):
        if isinstance(self.m, _core.SparseMatrix):
            return self.m
        c = self.m.tocoo()
        return _core.SparseMatrix.from_triplets(
            c.shape[0], c.shape[1], c.row.astype(np.int64).tolist(), c.col.astype(np.int64).tolist(), c.data.astype(float).tolist()
        )


def as_lazy_matrix(m):
    if isinstance(m, LazyMatrix):
        return m
    return SparseLiteral(m)


class MatrixSum(LazyMatrix):
    def __init__(self, a, b, alpha, beta):
        self.a, self.b, self.alpha, self.beta = a, b, alpha, beta

    def _compute(self):
        return self.a.evaluate().add(self.b.evaluate(), self.alpha, self.beta)


class MatrixScale(LazyMatrix):
    def __init__(self, a, c):
        self.a, self.c = a, c

    def _compute(self):
        return self.a.evaluate().scale(self.c)


class MatrixTranspose(LazyMatrix):
    def __init__(self, a):
        self.a = a

    def _compute(self):
        return self.a.evaluate().transpose()


class BlockMatrix(LazyMatrix):
    def __init__(self, blocks):
        self.blocks = [[None if b is None else as_lazy_matrix(b) for b in row] for row in blocks]

    def _compute(self):
        return _core.SparseMatrix.bmat([[None if b is None else b.evaluate() for b in row] for row in self.blocks])


class CondensedMatrix(LazyMatrix):
    def __init__(self, A, I):
        self.A, self.I = A, I

    def _compute(self):
        I = self.I.evaluate()
        return self.A.evaluate().submatrix(I.tolist(), I.tolist())


def bmat(blocks, format=None):
    """Lazy block matrix (like scipy.sparse.bmat)."""
    return BlockMatrix(blocks)


# ----------------------------------------------------------------- vectors --

class LazyVector(Lazy):
    """A dense vector computed on demand (``evaluate()`` returns numpy)."""

    def _bin(self, other, f, name):
        return VectorOp(self, other, f, name)

    def __add__(self, o):
        return self._bin(o, np.add, "+")

    def __radd__(self, o):
        return VectorOp(o, self, np.add, "+")

    def __sub__(self, o):
        return self._bin(o, np.subtract, "-")

    def __rsub__(self, o):
        return VectorOp(o, self, np.subtract, "-")

    def __mul__(self, o):
        return self._bin(o, np.multiply, "*")

    def __rmul__(self, o):
        return VectorOp(o, self, np.multiply, "*")

    def __truediv__(self, o):
        return self._bin(o, np.divide, "/")

    def __neg__(self):
        return VectorOp(-1.0, self, np.multiply, "*")

    def __array__(self, dtype=None, copy=None):
        v = self.evaluate()
        return v if dtype is None else v.astype(dtype)

    def __len__(self):
        return len(self.evaluate())

    def __getitem__(self, ix):
        return self.evaluate()[ix]

    @property
    def shape(self):
        return self.evaluate().shape

    @property
    def ndim(self):
        return 1


class AssembledVector(LazyVector):
    def __init__(self, form, vbasis, kwargs):
        self.form, self.vbasis, self.kwargs = form, vbasis, kwargs

    def _compute(self):
        return self.form._run(self.vbasis, self.kwargs)

    def _describe(self):
        return f"{self.form.__name__} on {self.vbasis!r}"


class VectorOp(LazyVector):
    def __init__(self, a, b, f, name):
        self.a, self.b, self.f, self.name = a, b, f, name

    def _compute(self):
        return self.f(evaluate(self.a), evaluate(self.b))


class MatVec(LazyVector):
    def __init__(self, A, x):
        self.A, self.x = A, x

    def _compute(self):
        return self.A.evaluate().matvec(np.ascontiguousarray(evaluate(self.x), dtype=float))


class Concatenate(LazyVector):
    def __init__(self, parts):
        self.parts = list(parts)

    def _compute(self):
        return np.concatenate([np.asarray(evaluate(p), dtype=float) for p in self.parts])


def concatenate(parts):
    """Lazy concatenation of vectors (for block systems)."""
    return Concatenate(parts)


class Zeros(LazyVector):
    def __init__(self, A):
        self.A = A

    def _compute(self):
        return np.zeros(self.A.evaluate().shape[1])


class CondensedVector(LazyVector):
    """b[I] - A[I, D] x[D]."""

    def __init__(self, A, b, x, I):
        self.A, self.b, self.x, self.I = A, b, x, I

    def _compute(self):
        A = self.A.evaluate()
        b = np.asarray(evaluate(self.b), dtype=float)
        x = np.asarray(evaluate(self.x), dtype=float)
        I = self.I.evaluate()
        xD = x.copy()
        xD[I] = 0.0
        if np.any(xD):
            b = b - A.matvec(xD)
        return b[I]


class AssembledScalar(Lazy):
    def __init__(self, form, basis, kwargs):
        self.form, self.basis, self.kwargs = form, basis, kwargs

    def _compute(self):
        return self.form._run(self.basis, self.kwargs)

    def __float__(self):
        return float(self.evaluate())

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.evaluate(), dtype=dtype)

    def _op(f):
        def g(self, o):
            return f(float(self), float(evaluate(o)))
        return g

    __add__ = _op(lambda a, b: a + b)
    __radd__ = _op(lambda a, b: b + a)
    __sub__ = _op(lambda a, b: a - b)
    __rsub__ = _op(lambda a, b: b - a)
    __mul__ = _op(lambda a, b: a * b)
    __rmul__ = _op(lambda a, b: b * a)
    __truediv__ = _op(lambda a, b: a / b)
    __pow__ = _op(lambda a, b: a ** b)
    del _op

    def __format__(self, spec):
        return format(float(self), spec)


# -------------------------------------------------------------------- dofs --

class LazyDofs(Lazy):
    def __init__(self, f, *deps):
        self.f, self.deps = f, deps

    def _compute(self):
        return np.asarray(self.f(*[evaluate(d) for d in self.deps]), dtype=np.int64)

    def __array__(self, dtype=None, copy=None):
        v = self.evaluate()
        return v if dtype is None else v.astype(dtype)

    def __len__(self):
        return len(self.evaluate())

    def __or__(self, other):
        return LazyDofs.union(self, other)

    @staticmethod
    def union(a, b):
        return LazyDofs(lambda x, y: np.union1d(np.asarray(x), np.asarray(y)), a, b)


def as_lazy_dofs(D):
    if isinstance(D, LazyDofs):
        return D
    if isinstance(D, DofsView):
        return LazyDofs(lambda v: v, D)
    if isinstance(D, dict):
        parts = list(D.values())
        return LazyDofs(lambda *xs: np.unique(np.concatenate([np.asarray(x).ravel() for x in xs])), *parts)
    if isinstance(D, (list, tuple)) and D and not isinstance(D[0], numbers.Number):
        return LazyDofs(lambda *xs: np.unique(np.concatenate([np.asarray(x).ravel() for x in xs])), *D)
    return LazyDofs(lambda v: np.asarray(v).ravel(), D)


# ----------------------------------------------------- assembly & solving --

def condense(A, b=None, x=None, I=None, D=None, expand=True):
    """Eliminate dofs lazily. Returns ``(A_II, b_I, x, I)`` (as scikit-fem with
    ``expand=True``) so that ``solve(*condense(A, b, D=D))`` works."""
    A = as_lazy_matrix(A)
    if (I is None) == (D is None):
        raise ValueError("give exactly one of I and D")
    if D is not None:
        D = as_lazy_dofs(D)
        I = LazyDofs(lambda Am, d: np.setdiff1d(np.arange(Am.shape[0]), d), A, D)
    else:
        I = as_lazy_dofs(I)
    xl = Zeros(A) if x is None else x
    AII = CondensedMatrix(A, I)
    if b is not None and _is_matrix_like(b):
        # generalized eigenvalue problem: the matrix b is condensed as A
        MII = CondensedMatrix(as_lazy_matrix(b), I)
        return (AII, MII, xl, I) if expand else (AII, MII)
    if b is None and x is not None:
        b = Zeros(A)   # as scikit-fem: condense(A, x=x, D=D) has a zero load
    if b is None:
        return AII
    bI = CondensedVector(A, b, xl, I)
    if expand:
        return AII, bI, xl, I
    return AII, bI


def _is_matrix_like(b):
    """A matrix (lazy, skfemx's, SciPy sparse) rather than a vector."""
    if isinstance(b, (LazyMatrix, _core.SparseMatrix)):
        return True
    return getattr(b, "ndim", None) == 2 and hasattr(b, "tocsr")


def solve(A, b, x=None, I=None, solver=None, **kwargs):
    """Assemble everything that is still lazy and solve.

    Linear systems: ``solver`` is ``None``/``"auto"`` (Cholesky if the
    matrix is symmetric, LU if it is unsymmetric or not positive definite),
    ``"lu"``, ``"cholesky"``, ``"cg"``, ``"gmres"``, ``"bicgstab"`` or
    ``solver_iter_pcg(...)``/``solver_iter_krylov(...)`` (in Rust; the
    condensed form starts from ``x`` on the free dofs; ``kwargs`` such as
    ``M=`` override their settings), or a callable ``solver(scipy_matrix,
    b, **kwargs)``. With ``A`` a SciPy ``LinearOperator`` the solver must be
    a ``solver_iter_krylov`` of a SciPy function.

    Eigenvalue problems: ``b`` a matrix (``solve(*condense(K, M, D=D))``)
    returns ``(L, X)``, see :func:`skfemx.eigen.solve_eigen`.
    """
    from .iterative import IterativeSolver
    if _is_matrix_like(b):
        from .eigen import solve_eigen
        return solve_eigen(A, b, x, I, solver, **kwargs)
    if isinstance(solver, str) and solver in ("cg", "gmres", "bicgstab"):
        solver = IterativeSolver(solver)
    bv = np.ascontiguousarray(evaluate(b), dtype=np.float64)
    if isinstance(solver, IterativeSolver) and not solver._in_rust and not _matrix_or_lazy(A):
        # a matrix-free operator (SciPy LinearOperator)
        y = solver(A, bv, **kwargs)
    else:
        A = as_lazy_matrix(A)
        Am = A.evaluate()
        if isinstance(solver, IterativeSolver):
            y = solver._run(Am, bv, solver._initial_guess(Am.shape[0], x, I), **kwargs)
        elif callable(solver):
            y = np.asarray(solver(A.to_scipy(), bv, **kwargs))
        else:
            y = Am.solve(bv, solver or "auto")
    if I is None:
        return y
    Iv = np.asarray(evaluate(as_lazy_dofs(I)))
    xv = np.array(evaluate(x), dtype=np.float64, copy=True)
    xv[Iv] = y
    return xv


def _matrix_or_lazy(A):
    if isinstance(A, (LazyMatrix, _core.SparseMatrix)):
        return True
    try:
        import scipy.sparse as sp
        return sp.issparse(A)
    except ImportError:
        return False


class EnforcedMatrix(LazyMatrix):
    """A with the rows D zeroed and their diagonal entries set to ``diag``."""

    def __init__(self, A, D, diag):
        self.A, self.D, self.diag = A, D, diag

    def _compute(self):
        return self.A.evaluate().enforce_rows(self.D.evaluate().tolist(), self.diag)


class EnforcedVector(LazyVector):
    """b with b[D] = diag * x[D]."""

    def __init__(self, b, x, D, diag):
        self.b, self.x, self.D, self.diag = b, x, D, diag

    def _compute(self):
        b = np.array(evaluate(self.b), dtype=float, copy=True)
        D = self.D.evaluate()
        b[D] = 0.0 if self.x is None else self.diag * np.asarray(evaluate(self.x), dtype=float)[D]
        return b


def enforce(A, b=None, x=None, I=None, D=None, diag=1.0, overwrite=False):
    """Enforce DOFs, as :func:`skfem.utils.enforce`: an alternative to
    :func:`condense` that keeps the system's size.

    The rows ``D`` of ``A`` are zeroed and their diagonal entries set to
    ``diag``; ``b[D] = diag * x[D]`` (``x`` defaults to zero). Give either
    ``D`` or ``I`` (the free DOFs). Returns ``A`` if ``b`` and ``x`` are not
    given, otherwise ``(A, b)``, so ``solve(*enforce(A, b, D=D))`` works.
    If ``b`` is a matrix (a mass matrix of an eigenvalue problem), its rows
    ``D`` are zeroed with ``diag=0``.

    The columns are not zeroed, so the enforced matrix is unsymmetric and
    ``solve`` uses LU; :func:`condense` keeps a symmetric matrix symmetric.
    ``overwrite`` is accepted for compatibility: the inputs are never
    modified.
    """
    A = as_lazy_matrix(A)
    if (I is None) == (D is None):
        raise ValueError("give exactly one of I and D")
    if D is not None:
        D = as_lazy_dofs(D)
    else:
        I = as_lazy_dofs(I)
        D = LazyDofs(lambda Am, i: np.setdiff1d(np.arange(Am.shape[0]), i), A, I)
    Aout = EnforcedMatrix(A, D, diag)
    if b is None and x is None:
        return Aout
    if b is None:
        b = Zeros(A)   # as scikit-fem: enforce(A, x=x, D=D) has a zero load
    if isinstance(b, (LazyMatrix, _core.SparseMatrix)) or hasattr(b, "tocsr"):
        return Aout, EnforcedMatrix(as_lazy_matrix(b), D, 0.0)
    return Aout, EnforcedVector(b, x, D, diag)


class _NonlinearJacobian(NonlinearPart, LazyMatrix):
    pass


class _NonlinearRHS(NonlinearPart, LazyVector):
    pass
