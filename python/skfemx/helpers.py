"""Form helpers mirroring :mod:`skfem.helpers`.

All functions operate on symbolic expressions (see :mod:`skfemx.expr`) and
compile down to elementwise arithmetic, gather, stack and sum.
"""

import numpy as np

from .expr import Expr, as_expr, stack, transpose as _transpose

__all__ = [
    "grad", "d", "div", "curl", "sym_grad", "dot", "ddot", "dddot", "ddddot", "mul", "prod",
    "trace", "transpose", "eye", "identity", "det", "inv", "cross", "mag",
    "dd", "hessian", "laplacian", "inner", "jump",
]


def grad(u):
    """Gradient; for vector fields ``grad(u)[i, j] = du_i/dx_j``."""
    if hasattr(u, "grad"):
        return u.grad
    raise TypeError("grad() needs a trial/test function or an interpolated field")


d = grad


def dot(u, v):
    """Contraction over the first index: ``sum_i u_i v_i``."""
    u, v = as_expr(u), as_expr(v)
    if u.shape == () or v.shape == ():
        return u * v
    if u.shape[0] != v.shape[0]:
        raise ValueError(f"dot: incompatible shapes {u.shape} and {v.shape}")
    if u.ndim == 1 and v.ndim == 1:
        return (u * v).sum()
    terms = [u[i] * v[i] for i in range(u.shape[0])]
    out = terms[0]
    for t in terms[1:]:
        out = out + t
    return out


def inner(u, v):
    """Inner product of tensors of equal shape (``u * v``, ``dot``, ``ddot``, ...)."""
    u, v = as_expr(u), as_expr(v)
    if u.shape != v.shape:
        raise ValueError(f"inner: shapes {u.shape} and {v.shape} differ")
    return u * v if u.shape == () else (u * v).sum()


def _contract(name, rank, A, B):
    A, B = as_expr(A), as_expr(B)
    if A.shape != B.shape or A.ndim != rank:
        raise ValueError(f"{name}: needs two rank-{rank} tensors of equal shape, got {A.shape} and {B.shape}")
    return (A * B).sum()


def ddot(A, B):
    """Double contraction ``sum_ij A_ij B_ij``."""
    return _contract("ddot", 2, A, B)


def dddot(A, B):
    """Triple contraction ``sum_ijk A_ijk B_ijk``."""
    return _contract("dddot", 3, A, B)


def ddddot(A, B):
    """Quadruple contraction ``sum_ijkl A_ijkl B_ijkl``.

    For example ``ddddot(C, prod(sym_grad(v), sym_grad(u)))`` is
    ``(C : eps(u)) : eps(v) = C_ijkl eps(v)_ij eps(u)_kl``; with a tangent
    that has major symmetry (``C_ijkl = C_klij``) the order of ``u`` and ``v``
    does not matter.
    """
    return _contract("ddddot", 4, A, B)


def mul(A, x):
    """Matrix-vector or matrix-matrix product."""
    A, x = as_expr(A), as_expr(x)
    if A.ndim == 2 and x.ndim == 1:
        return stack([(A[i] * x).sum() for i in range(A.shape[0])])
    if A.ndim == 2 and x.ndim == 2:
        xt = _transpose(x)
        return stack([stack([(A[i] * xt[j]).sum() for j in range(x.shape[1])]) for i in range(A.shape[0])])
    if A.ndim == 1 and x.ndim == 2:
        xt = _transpose(x)
        return stack([(A * xt[j]).sum() for j in range(x.shape[1])])
    return A * x


def _outer(u, v):
    if u.ndim == 0:
        return u * v
    return stack([_outer(u[i], v) for i in range(u.shape[0])])


def prod(u, v, w=None):
    """Outer (tensor) product of tensors of any rank: ``u_I v_J`` (``u_I v_J w_K``).

    For vectors this is ``u_i v_j`` as in :func:`skfem.helpers.prod`; for
    matrices it is the rank-4 tensor ``A_ij B_kl``.
    """
    out = _outer(as_expr(u), as_expr(v))
    return out if w is None else _outer(out, as_expr(w))


def trace(A):
    A = as_expr(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("trace: needs a square matrix")
    n = A.shape[0]
    return Expr("gather", [A], ints=[i * n + i for i in range(n)], shape=(n,)).sum()


def transpose(A):
    return _transpose(A)


def div(u):
    """Divergence of a vector field."""
    if not hasattr(u, "grad"):
        raise TypeError("div() needs a trial/test function or an interpolated field")
    if getattr(u, "div", None) is not None:
        # the element provides the divergence (H(div) elements)
        return u.div
    g = u.grad
    if g.ndim != 2:
        raise ValueError("div() needs a vector-valued function")
    return trace(g)


def curl(u):
    """Curl: 2D scalar -> vector, 2D vector -> scalar, 3D vector -> vector."""
    if getattr(u, "curl", None) is not None:
        # the element provides the curl (H(curl) elements)
        return u.curl
    g = grad(u)
    if g.ndim == 1 and g.shape[0] == 2:
        return stack([g[1], -g[0]])
    if g.ndim == 2 and g.shape == (2, 2):
        return g[1, 0] - g[0, 1]
    if g.ndim == 2 and g.shape == (3, 3):
        return stack([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]])
    raise ValueError("curl: unsupported shape")


def sym_grad(u):
    g = grad(u)
    return 0.5 * (g + _transpose(g))


def eye(w, size):
    """``w`` times the identity matrix of the given size."""
    w = as_expr(w)
    zero = as_expr(0.0)
    return stack([stack([w if i == j else zero * w for j in range(size)]) for i in range(size)])


def identity(w, N=None):
    """Identity matrix with the dimension of ``w`` (an expression or form params)."""
    if N is None:
        if hasattr(w, "x"):
            N = w.x.shape[0]
        else:
            N = as_expr(w).shape[0]
    return eye(1.0, N)


def det(A):
    A = as_expr(A)
    if A.shape == (2, 2):
        return A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if A.shape == (3, 3):
        return (
            A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
            - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
            + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])
        )
    raise ValueError("det: needs a 2x2 or 3x3 matrix")


def inv(A):
    A = as_expr(A)
    D = det(A)
    if A.shape == (2, 2):
        return stack([stack([A[1, 1], -A[0, 1]]), stack([-A[1, 0], A[0, 0]])]) / D
    if A.shape == (3, 3):
        rows = []
        for a in range(3):
            row = []
            for b in range(3):
                a1, a2 = (b + 1) % 3, (b + 2) % 3
                b1, b2 = (a + 1) % 3, (a + 2) % 3
                row.append(A[a1, b1] * A[a2, b2] - A[a1, b2] * A[a2, b1])
            rows.append(stack(row))
        return stack(rows) / D
    raise ValueError("inv: needs a 2x2 or 3x3 matrix")


def cross(u, v):
    u, v = as_expr(u), as_expr(v)
    if u.shape == (3,) and v.shape == (3,):
        return stack([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])
    if u.shape == (2,) and v.shape == (2,):
        return u[0] * v[1] - u[1] * v[0]
    raise ValueError("cross: needs two 2D or 3D vectors")


def mag(u):
    u = as_expr(u)
    return np.sqrt(dot(u, u))


def dd(u):
    raise NotImplementedError("second derivatives (dd/hessian) are not supported by this prototype")


hessian = dd
laplacian = dd


class _Signed(Expr):
    """``sign * u`` for a function ``u``, keeping ``.grad`` (and div/curl)."""

    def __init__(self, u, sign):
        e = as_expr(u) * sign
        Expr.__init__(self, e.op, e.args, e.ints, e.floats, e.shape)
        for a in ("grad", "div", "curl"):
            g = getattr(u, a, None)
            setattr(self, a, None if g is None else g * sign)

    @property
    def value(self):
        return self


def jump(w, *args):
    """scikit-fem's ``jump``: with ``asm(form, [b0, b1], [b0, b1])`` (lists
    of bases, ``w.idx`` the positions of the bases of the block), the
    arguments times ``(-1) ** w.idx[i]``; without ``w.idx`` the arguments
    unchanged."""
    if not hasattr(w, "idx"):
        return args
    out = [arg if w.idx[i] % 2 == 0 else _Signed(arg, -1.0) for i, arg in enumerate(args)]
    return out[0] if len(out) == 1 else tuple(out)
