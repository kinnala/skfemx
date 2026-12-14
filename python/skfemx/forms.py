"""BilinearForm, LinearForm and Functional with scikit-fem syntax.

``form.assemble(...)`` and ``asm(form, ...)`` return lazy objects; the form is
traced, compiled and assembled in Rust only when a result is needed.
"""

import numpy as np

from . import _core
from .basis import AbstractBasis
from .expr import Expr, FunctionExpr, as_expr, serialize
from .fields import Collector, dof_fields, normalize_args, require_dofs


class FormExtraParams:
    """The ``w`` argument: ``w.x``, ``w.n``, ``w.h``, fields and constants.

    ``w.x`` has ``gdim`` components. ``w.n`` is the outward unit normal on
    facet bases (the conormal on surfaces in 3D, the outward tangent at the
    ends of curves) and, as in scikit-fem, the unit normal of the cells of
    curves in 2D and surfaces in 3D on cell bases (oriented by the element's
    vertex order). ``w.t`` is the unit tangent of curves (cell bases)."""

    def __init__(self, dim, facet, values, tdim=None):
        tdim = dim if tdim is None else tdim
        self.x = Expr("x", shape=(dim,))
        self.h = Expr("h", shape=())
        self._n = Expr("n", shape=(dim,)) if facet or dim == tdim + 1 else None
        self._t = Expr("t", shape=(dim,)) if not facet and tdim == 1 and dim > 1 else None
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
            raise ValueError("w.t is only available on cell bases of curves in 2D and 3D")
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


class Form:
    kind = None

    def __init__(self, form=None, dtype=np.float64, nthreads=0, **params):
        if dtype not in (float, np.float64):
            raise NotImplementedError("only real-valued forms are supported")
        self.form = form
        self.params = params
        self._cache = {}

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
            return FormExtraParams(dim, vbasis._is_facet, build(), vbasis.mesh._dim)
        return col, key, make_w

    def _compile(self, ubasis, vbasis, kwargs, kind=None):
        col, key, make_w = self._prepare(ubasis, vbasis, kwargs)
        kind = kind or self.kind
        ckey = (
            kind,
            ubasis.elem.spec if ubasis is not None else None,
            vbasis.elem.spec,
            vbasis._is_facet,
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
        pair and solves reuse the symbolic factorisation (as long as condense keeps the same dofs)."""
        from .lazy import AssembledMatrix
        if not isinstance(ubasis, AbstractBasis):
            raise TypeError("assemble expects a basis")
        vbasis = vbasis if vbasis is not None else ubasis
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
        from .lazy import AssembledVector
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
        return AssembledScalar(self, basis, self._freeze(None, basis, kwargs))

    def _run(self, basis, kwargs):
        compiled, col = self._compile(None, basis, kwargs)
        return _core.assemble_functional(compiled, basis._core, col.fields_arg(), col.qdata_arg())

    def elemental(self, basis, **kwargs):
        """Integral over each element (facet), shape ``(nelems,)``: the
        integrand evaluated at the quadrature points by the compiled tape,
        times ``basis.dx``, summed per element (as scikit-fem)."""
        from .fields import STATS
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
        ckey = ("nl", basis.elem.spec, basis._is_facet, basis.mesh._dim, basis.mesh._gdim, self.hessian, key)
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
