"""BilinearForm, LinearForm and Functional with scikit-fem syntax.

``form.assemble(...)`` and ``asm(form, ...)`` return lazy objects; the form is
traced, compiled and assembled in Rust only when a result is needed.
"""

import numbers

import numpy as np

from . import _core
from .basis import AbstractBasis, FieldSpec
from .expr import Expr, FunctionExpr, as_expr, serialize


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
    def _prepare(self, ubasis, vbasis, kwargs):
        """Split kwargs into Rust fields and constants; build ``w``."""
        kwargs = {**self.params, **kwargs}
        default = ubasis if ubasis is not None else vbasis
        fields = []
        values = {}
        key = []
        dim = vbasis.mesh._gdim
        for name, val in kwargs.items():
            from .lazy import LazyVector
            if isinstance(val, (np.ndarray, LazyVector)) and np.ndim(val) == 1 or isinstance(val, list):
                # copy now: lazy assembly must not see later in-place updates (x += dx)
                val = FieldSpec(default, np.array(val, dtype=float) if not isinstance(val, LazyVector) else val)
            if isinstance(val, FieldSpec):
                if val.basis.mesh is not vbasis.mesh:
                    raise ValueError(f"field '{name}' lives on a different mesh")
                fidx = len(fields)
                fields.append(val)
                comps = val.basis._components()
                fe = [FunctionExpr("field", c, vdim, dim, vec, field=fidx) for c, (vec, vdim, _) in enumerate(comps)]
                values[name] = fe[0] if len(fe) == 1 else tuple(fe)
                key.append((name, "field", val.basis.elem.spec))
            elif isinstance(val, numbers.Number) or (isinstance(val, np.ndarray) and val.ndim == 0):
                values[name] = float(val)
                key.append((name, "const", float(val)))
            elif isinstance(val, np.ndarray) and val.ndim >= 1 and val.size <= 9:
                values[name] = as_expr(val)
                key.append((name, "array", tuple(val.ravel()), val.shape))
            else:
                raise TypeError(
                    f"unsupported form parameter '{name}' ({type(val).__name__}); "
                    "pass numbers, small constant arrays, dof vectors or basis.interpolate(x)"
                )
        w = FormExtraParams(dim, vbasis._is_facet, values, vbasis.mesh._dim)
        return w, fields, tuple(key)

    def _compile(self, ubasis, vbasis, kwargs):
        w, fields, key = self._prepare(ubasis, vbasis, kwargs)
        ckey = (
            ubasis.elem.spec if ubasis is not None else None,
            vbasis.elem.spec,
            vbasis._is_facet,
            vbasis.mesh._dim,
            vbasis.mesh._gdim,
            key,
        )
        compiled = self._cache.get(ckey)
        if compiled is None:
            args = self._trace_args(ubasis, vbasis)
            out = self.form(*args, w)
            out = as_expr(out)
            if out.shape != ():
                raise ValueError(f"{self!r} must return a scalar, got shape {out.shape}")
            nodes, root = serialize(out)
            compiled = _core.compile_form(nodes, root, self.kind, getattr(self, "_kernel", None))
            self._cache[ckey] = compiled
        return compiled, fields

    @staticmethod
    def _fields_arg(fields):
        return [(f.basis._core, f.values()) for f in fields]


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
        return AssembledMatrix(self, ubasis, vbasis if vbasis is not None else ubasis, kwargs, cache)

    def _run(self, ubasis, vbasis, kwargs, cache=False):
        compiled, fields = self._compile(ubasis, vbasis, kwargs)
        return _core.assemble_bilinear(compiled, ubasis._core, vbasis._core, self._fields_arg(fields), cache)


class LinearForm(Form):
    """``@LinearForm def l(v, w)``; for composite elements ``def l(v1, v2, ..., w)``."""

    kind = "linear"

    def _trace_args(self, ubasis, vbasis):
        return vbasis._args("test")

    def assemble(self, vbasis, **kwargs):
        from .lazy import AssembledVector
        return AssembledVector(self, vbasis, kwargs)

    def _run(self, vbasis, kwargs):
        compiled, fields = self._compile(None, vbasis, kwargs)
        return _core.assemble_linear(compiled, vbasis._core, self._fields_arg(fields))


class Functional(Form):
    """``@Functional def f(w)``: integral of an expression of fields and coordinates."""

    kind = "functional"

    def _trace_args(self, ubasis, vbasis):
        return []

    def assemble(self, basis, **kwargs):
        from .lazy import AssembledScalar
        return AssembledScalar(self, basis, kwargs)

    def _run(self, basis, kwargs):
        compiled, fields = self._compile(None, basis, kwargs)
        return _core.assemble_functional(compiled, basis._core, self._fields_arg(fields))

    def elemental(self, basis, **kwargs):
        raise NotImplementedError("elemental functionals are not supported")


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
        if x is not None and not hasattr(x, "evaluate"):
            x = np.array(x, dtype=float)
        return NonlinearPart(self, basis, x, kwargs, cache, 0), NonlinearPart(self, basis, x, kwargs, cache, 1)

    def _compile_nl(self, basis, x, kwargs):
        if x is None:
            x = _ZerosOf(basis)
        w, fields, key = self._prepare(basis, basis, {"__x__": FieldSpec(basis, x), **kwargs})
        u = w._values.pop("__x__")
        u = list(u) if isinstance(u, tuple) else [u]
        ckey = ("nl", basis.elem.spec, basis._is_facet, basis.mesh._dim, basis.mesh._gdim, self.hessian, key[1:])
        compiled = self._cache.get(ckey)
        if compiled is None:
            args = u if self.hessian else u + basis._args("test")
            out = as_expr(self.form(*args, w))
            if out.shape != ():
                raise ValueError(f"{self!r} must return a scalar, got shape {out.shape}")
            nodes, root = serialize(out)
            compiled = _core.compile_nonlinear_form(nodes, root, self.hessian)
            self._cache[ckey] = compiled
        return compiled, fields

    def _run(self, basis, x, kwargs, cache, part):
        (jac, res), fields = self._compile_nl(basis, x, kwargs)
        f = self._fields_arg(fields)
        if part == 0:
            return _core.assemble_bilinear(jac, basis._core, basis._core, f, cache)
        return -_core.assemble_linear(res, basis._core, f)


class _ZerosOf:
    """Lazy zero vector of a basis' size (the default linearisation point)."""

    def __init__(self, basis):
        self.basis = basis

    def evaluate(self):
        return np.zeros(self.basis.N)
