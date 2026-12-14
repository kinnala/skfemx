"""BilinearForm, LinearForm and Functional with scikit-fem syntax.

``form.assemble(...)`` and ``asm(form, ...)`` return lazy objects; the form is
traced, compiled and assembled in Rust only when a result is needed.
"""

import numpy as np

from . import _core
from .basis import AbstractBasis, CompositeBasis
from .expr import Expr, FunctionExpr, as_expr, serialize
from .fields import Collector, dof_fields, normalize_args, require_dofs


class FormExtraParams:
    """The ``w`` argument: ``w.x``, ``w.n``, ``w.h``, fields and constants.

    ``w.x`` has ``gdim`` components. ``w.n`` is the outward unit normal on
    facet bases (the conormal on surfaces in 3D, the outward tangent at the
    ends of curves; on interior facets outward from ``f2t[0]``, on both
    sides) and, as in scikit-fem, the unit normal of the cells of curves in
    2D and surfaces in 3D on cell bases (oriented by the element's vertex
    order). ``w.t`` is the unit tangent of curves (cell bases) and of edges
    (edge bases). ``kind`` is the kind of the basis: ``"cell"``,
    ``"facet"`` or ``"edge"``. ``idx`` (scikit-fem's ``w.idx``, for
    ``helpers.jump``) is set when ``asm`` is given lists of bases."""

    def __init__(self, dim, kind, values, tdim=None, idx=None):
        tdim = dim if tdim is None else tdim
        cell = kind == "cell"
        self.x = Expr("x", shape=(dim,))
        self.h = Expr("h", shape=())
        self._n = Expr("n", shape=(dim,)) if kind == "facet" or (cell and dim == tdim + 1) else None
        self._t = Expr("t", shape=(dim,)) if kind == "edge" or (cell and tdim == 1 and dim > 1) else None
        if idx is not None:
            self.idx = tuple(idx)
        self._values = values

    @property
    def n(self):
        if self._n is None:
            raise ValueError("w.n is only available on a FacetBasis, or on cells of curves in 2D and surfaces in 3D")
        return self._n

    @property
    def t(self):
        if self._t is None:
            if "t" in self._values:
                return self._values["t"]
            raise ValueError("w.t is only available on an EdgeBasis and on cell bases of curves in 2D and 3D")
        return self._t

    def __getitem__(self, key):
        return self._values[key]

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        try:
            return self._values[key]
        except KeyError:
            raise AttributeError(f"form parameter '{key}' was not passed to assemble") from None

    def get(self, key, default=None):
        return self._values.get(key, default)

    def __contains__(self, key):
        return key in self._values


class _Zero(Expr):
    """A zero standing for a function of another basis of a composite basis:
    its value, gradient (and div/curl where the element has them) vanish."""

    def __init__(self, like):
        z = as_expr(np.zeros(like.shape)) if like.shape else Expr("const", floats=[0.0])
        Expr.__init__(self, z.op, z.args, z.ints, z.floats, z.shape)
        self.grad = as_expr(np.zeros(like.grad.shape))
        self.div = None if like.div is None else Expr("const", floats=[0.0])
        self.curl = None if like.curl is None else as_expr(np.zeros(like.curl.shape)) if like.curl.shape else Expr(
            "const", floats=[0.0])

    @property
    def value(self):
        return self


def _bases_of(b):
    return list(b.bases) if isinstance(b, CompositeBasis) else [b]


def _shape_key(bases):
    """What the zero placeholders of a block depend on."""
    return tuple((b.elem.spec, b.mesh._gdim) for b in bases)


def _bilinear_block(form, ub, vb, i, j):
    """``form`` on trial basis ``ub[i]`` and test basis ``vb[j]`` alone."""
    nu = len(ub[i]._args("trial"))
    su = sum(len(b._args("trial")) for b in ub[:i])
    sv = sum(len(b._args("test")) for b in vb[:j])

    def fn(*a):
        uargs = _block_args(ub, i, "trial")
        vargs = _block_args(vb, j, "test")
        uargs[su:su + nu] = a[:nu]
        vargs[sv:sv + len(a) - 1 - nu] = a[nu:-1]
        return form(*uargs, *vargs, a[-1])
    return fn


def _linear_block(form, vb, j):
    sv = sum(len(b._args("test")) for b in vb[:j])

    def fn(*a):
        vargs = _block_args(vb, j, "test")
        vargs[sv:sv + len(a) - 1] = a[:-1]
        return form(*vargs, a[-1])
    return fn


def _block_args(bases, k, role):
    """Arguments of a form on composite bases when only basis ``k`` carries
    the ``role`` functions: zeros for the others."""
    out = []
    for i, b in enumerate(bases):
        a = b._args(role)
        out += a if i == k else [_Zero(x) for x in a]
    return out


class Form:
    kind = None

    def __init__(self, form=None, dtype=np.float64, nthreads=0, **params):
        if dtype not in (float, np.float64):
            raise NotImplementedError("only real-valued forms are supported")
        self.form = form
        self.params = params
        self._cache = {}
        # scikit-fem's w.idx: the positions of the bases in asm(form, [..], [..])
        self._idx = None

    def _indexed(self, idx):
        """This form with ``w.idx = idx`` (``asm`` with lists of bases)."""
        f = type(self).__new__(type(self))
        f.__dict__.update(self.__dict__)
        f._idx = tuple(idx)
        f._cache = {}
        return f

    def _block(self, key, fn):
        """The form restricted to one pair of bases of composite bases, as a
        form of the same kind (cached)."""
        blocks = self.__dict__.setdefault("_blocks", {})
        if key not in blocks:
            f = type(self).__new__(type(self))
            f.__dict__.update(self.__dict__)
            f.form = fn
            f._cache = {}
            f._blocks = {}
            blocks[key] = f
        return blocks[key]

    def __call__(self, *args, **kwargs):
        if self.form is None and len(args) == 1 and callable(args[0]):
            return type(self)(args[0], **self.params)
        raise TypeError("forms are evaluated with .assemble() or asm()")

    @property
    def __name__(self):
        return getattr(self.form, "__name__", type(self).__name__)

    def __repr__(self):
        return f"<{type(self).__name__} {self.__name__}>"

    # -- tracing ------------------------------------------------------------
    def _freeze(self, ubasis, vbasis, kwargs):
        """Classify the arguments when ``assemble`` is called: arrays are
        copied then, so lazy results never see later in-place updates."""
        default = ubasis if ubasis is not None else vbasis
        return normalize_args({**self.params, **kwargs}, default)

    def _prepare(self, ubasis, vbasis, kwargs, first=None):
        """Collect the fields and quadrature arrays of the (frozen)
        arguments; returns the collector, the cache key and a builder of
        ``w``. ``first`` (the unknown of a NonlinearForm) becomes field 0."""
        col = Collector(vbasis)
        if first is not None:
            col.field(first)
        key, build = col.bind(kwargs)

        def make_w():
            dim = vbasis.mesh._gdim
            return FormExtraParams(dim, vbasis._kind, build(), vbasis.mesh._dim, self._idx)
        return col, key, make_w

    def _compile(self, ubasis, vbasis, kwargs, kind=None):
        col, key, make_w = self._prepare(ubasis, vbasis, kwargs)
        kind = kind or self.kind
        ckey = (
            kind,
            ubasis.elem.spec if ubasis is not None else None,
            vbasis.elem.spec,
            vbasis._kind,
            self._idx,
            vbasis.mesh._dim,
            vbasis.mesh._gdim,
            key,
        )
        compiled = self._cache.get(ckey)
        if compiled is None:
            args = self._trace_args(ubasis, vbasis) if kind != "pointwise" else []
            out = self.form(*args, make_w())
            out = as_expr(out)
            if out.shape != ():
                raise ValueError(f"{self!r} must return a scalar, got shape {out.shape}")
            nodes, root = serialize(out)
            kernel = getattr(self, "_kernel", None) if kind != "pointwise" else None
            compiled = _core.compile_form(nodes, root, kind, kernel)
            self._cache[ckey] = compiled
        return compiled, col


class BilinearForm(Form):
    """``@BilinearForm def a(u, v, w)``; for composite elements
    ``def a(u1, u2, ..., v1, v2, ..., w)``."""

    kind = "bilinear"

    def _trace_args(self, ubasis, vbasis):
        return ubasis._args("trial") + vbasis._args("test")

    def assemble(self, ubasis, vbasis=None, *, cache=False, **kwargs):
        """Lazy assembly. With ``cache=True`` the sparsity pattern is kept
        value-independent (explicit zeros are stored), the CSR pattern
        and the position of every element entry are cached for the basis
        pair and solves reuse the symbolic factorisation (as long as condense keeps the same dofs).

        On composite bases (``b1 @ b2``, ``b1 * b2``) the form takes the
        functions of every basis, ``(u1, u2, v1, v2, w)``."""
        from .lazy import AssembledMatrix, bmat
        vbasis = vbasis if vbasis is not None else ubasis
        if isinstance(ubasis, CompositeBasis) or isinstance(vbasis, CompositeBasis):
            ub, vb = _bases_of(ubasis), _bases_of(vbasis)
            blocks = [[None] * len(ub) for _ in vb]
            for j, v in enumerate(vb):
                for i, u in enumerate(ub):
                    blk = self._block(("bilinear", i, j, _shape_key(ub), _shape_key(vb)),
                                      _bilinear_block(self.form, ub, vb, i, j))
                    blocks[j][i] = AssembledMatrix(blk, u, v, blk._freeze(u, v, kwargs), cache)
            composites = [b for b in (ubasis, vbasis) if isinstance(b, CompositeBasis)]
            if all(b.equal_dofnum for b in composites):
                # the same DOFs on every basis: the blocks add up
                out = None
                for row in blocks:
                    for a in row:
                        out = a if out is None else out + a
                return out
            return bmat(blocks)
        if not isinstance(ubasis, AbstractBasis):
            raise TypeError("assemble expects a basis")
        return AssembledMatrix(self, ubasis, vbasis, self._freeze(ubasis, vbasis, kwargs), cache)

    def _run(self, ubasis, vbasis, kwargs, cache=False):
        compiled, col = self._compile(ubasis, vbasis, kwargs)
        return _core.assemble_bilinear(compiled, ubasis._core, vbasis._core, col.fields_arg(), cache, col.qdata_arg())


class LinearForm(Form):
    """``@LinearForm def l(v, w)``; for composite elements ``def l(v1, v2, ..., w)``."""

    kind = "linear"

    def _trace_args(self, ubasis, vbasis):
        return vbasis._args("test")

    def assemble(self, vbasis, **kwargs):
        from .lazy import AssembledVector, concatenate
        if isinstance(vbasis, CompositeBasis):
            vb = vbasis.bases
            parts = []
            for j, v in enumerate(vb):
                blk = self._block(("linear", j, _shape_key(vb)), _linear_block(self.form, vb, j))
                parts.append(AssembledVector(blk, v, blk._freeze(None, v, kwargs)))
            if vbasis.equal_dofnum:
                out = parts[0]
                for p in parts[1:]:
                    out = out + p
                return out
            return concatenate(parts)
        return AssembledVector(self, vbasis, self._freeze(None, vbasis, kwargs))

    def _run(self, vbasis, kwargs):
        compiled, col = self._compile(None, vbasis, kwargs)
        return _core.assemble_linear(compiled, vbasis._core, col.fields_arg(), col.qdata_arg())


class Functional(Form):
    """``@Functional def f(w)``: integral of an expression of fields and coordinates."""

    kind = "functional"

    def _trace_args(self, ubasis, vbasis):
        return []

    def assemble(self, basis, **kwargs):
        from .lazy import AssembledScalar
        if isinstance(basis, CompositeBasis):
            basis = basis.bases[0]
        return AssembledScalar(self, basis, self._freeze(None, basis, kwargs))

    def _run(self, basis, kwargs):
        compiled, col = self._compile(None, basis, kwargs)
        return _core.assemble_functional(compiled, basis._core, col.fields_arg(), col.qdata_arg())

    def elemental(self, basis, **kwargs):
        """Integral over each element (facet), shape ``(nelems,)``: the
        integrand evaluated at the quadrature points by the compiled tape,
        times ``basis.dx``, summed per element (as scikit-fem)."""
        from .fields import STATS
        if isinstance(basis, CompositeBasis):
            basis = basis.bases[0]
        kwargs = self._freeze(None, basis, kwargs)
        compiled, col = self._compile(None, basis, kwargs, kind="pointwise")
        vals = _core.evaluate_pointwise(compiled, basis._core, col.fields_arg(), col.qdata_arg())[0]
        STATS["materialized"] += 1
        return np.sum(vals * np.asarray(basis.dx), axis=1)


class NonlinearForm(Form):
    """A nonlinear form, linearised by symbolic differentiation in Rust.

    As in ``skfem.autodiff``: either ``form(u, v, w)``, linear in the test
    function ``v``, or ``form(u, w)`` with ``hessian=True``, an energy whose
    first variation is the residual and second variation the Jacobian.
    For composite elements the arguments are ``(u1, ..., v1, ..., w)``.

    ``assemble(basis, x=None, cache=False, **kwargs)`` returns the lazy pair
    ``(J, -F(x))`` so that ``x += solve(*condense(J, f, D=D))`` is a Newton
    step. With ``cache=True`` the Jacobian keeps a fixed sparsity pattern and
    repeated solves reuse the symbolic factorisation.
    """

    kind = "nonlinear"

    def __init__(self, form=None, dtype=np.float64, nthreads=0, hessian=False, **params):
        super().__init__(form, dtype=dtype, nthreads=nthreads, **params)
        self.hessian = hessian

    def __call__(self, *args, **kwargs):
        if self.form is None and len(args) == 1 and callable(args[0]):
            return type(self)(args[0], hessian=self.hessian, **self.params)
        raise TypeError("forms are evaluated with .assemble() or asm()")

    def assemble(self, basis, x=None, *, cache=False, **kwargs):
        from .lazy import NonlinearPart
        if not isinstance(basis, AbstractBasis):
            raise TypeError("assemble expects a basis")
        x = require_dofs(x, "NonlinearForm.assemble(x=...)")
        if x is not None and not hasattr(x, "evaluate"):
            x = np.array(x, dtype=float)
        kwargs = self._freeze(basis, basis, kwargs)
        return NonlinearPart(self, basis, x, kwargs, cache, 0), NonlinearPart(self, basis, x, kwargs, cache, 1)

    def _compile_nl(self, basis, x, kwargs):
        if x is None:
            x = _ZerosOf(basis)
        unknown = dof_fields(basis, x)
        unknown = unknown if isinstance(unknown, tuple) else (unknown,)
        col, key, make_w = self._prepare(basis, basis, kwargs, first=unknown[0]._node)
        ckey = ("nl", basis.elem.spec, basis._kind, basis.mesh._dim, basis.mesh._gdim, self.hessian, key)
        compiled = self._cache.get(ckey)
        if compiled is None:
            w = make_w()
            dim = basis.mesh._gdim
            u = [FunctionExpr("field", c, vdim, dim, vec, field=0, provides=pr)
                 for c, ((vec, vdim, _), pr) in enumerate(zip(basis._components(), basis._provides()))]
            args = u if self.hessian else u + basis._args("test")
            out = as_expr(self.form(*args, w))
            if out.shape != ():
                raise ValueError(f"{self!r} must return a scalar, got shape {out.shape}")
            nodes, root = serialize(out)
            compiled = _core.compile_nonlinear_form(nodes, root, self.hessian)
            self._cache[ckey] = compiled
        return compiled, col

    def _run(self, basis, x, kwargs, cache, part):
        (jac, res), col = self._compile_nl(basis, x, kwargs)
        f, q = col.fields_arg(), col.qdata_arg()
        if part == 0:
            return _core.assemble_bilinear(jac, basis._core, basis._core, f, cache, q)
        return -_core.assemble_linear(res, basis._core, f, q)


class _ZerosOf:
    """Lazy zero vector of a basis' size (the default linearisation point)."""

    def __init__(self, basis):
        self.basis = basis

    def evaluate(self):
        return np.zeros(self.basis.N)
