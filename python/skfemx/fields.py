"""Quadrature-point data: the lazy :class:`Field` and the materialized
:class:`QuadratureField`.

``basis.interpolate(...)`` always returns a :class:`Field`. A field is lazy and
holds one of two kinds of node:

* a DOF-vector leaf (``field.is_dof_field``): a basis and a copy of a DOF
  vector. It has values, gradients (``.grad``) and can be evaluated on any
  basis of the same mesh;
* an expression node: a form-language callable ``f(w)`` and its arguments,
  which may themselves be fields. Passed to ``assemble`` on a basis with the
  same quadrature, the expression is compiled into the consuming form (it is
  never stored at quadrature points); everywhere else it is evaluated by the
  compiled Rust tape into a :class:`QuadratureField`.

:class:`QuadratureField` is an ``ndarray`` of shape ``(..., nelems, nqp)``
(scikit-fem's layout) tied to the quadrature of a basis (its
:class:`QuadratureSignature`). Plain arrays of that shape are accepted as form
arguments as well; they are checked by shape only.

Unlike scikit-fem's ``DiscreteField``, :class:`Field` is not an ``ndarray``:
NumPy functions and arithmetic work on it through ``__array__`` and
``__array_ufunc__`` (they materialize it and return plain arrays) and
``field.value`` returns the array, but ``isinstance(f, np.ndarray)`` is
false and array methods (``f.reshape``, ``f.sum()``) are not available on
the field itself.
"""

import numbers

import numpy as np

from . import _core
from .expr import Expr, FunctionExpr, as_expr, serialize

# number of evaluations of fields at quadrature points in Rust (tests check
# that inlined expressions are never materialized)
STATS = {"materialized": 0}


# ------------------------------------------------------------- signature --

class QuadratureSignature:
    """The quadrature points of a basis: kind (cell, facet or edge), mesh
    object, items (all elements, or the facets or edges) and integration
    order. Data created on one basis can be used with another basis only if
    their signatures are equal. Both sides of the same facets have the same
    points (``side`` is informative only)."""

    __slots__ = ("kind", "mesh", "entities", "side", "intorder", "nitems", "nqp")

    def __init__(self, basis):
        self.kind = basis._kind
        self.mesh = basis.mesh
        self.entities = None if basis._kind == "cell" else np.asarray(basis._entity_list())
        self.side = basis._side
        self.intorder = basis.intorder
        self.nitems = basis.nelems
        self.nqp = basis.nqp

    def __eq__(self, other):
        if not isinstance(other, QuadratureSignature):
            return NotImplemented
        if self is other:
            return True
        if (self.kind, self.intorder, self.nitems, self.nqp) != (
                other.kind, other.intorder, other.nitems, other.nqp):
            return False
        if self.mesh is not other.mesh:
            return False
        if self.entities is not None and not np.array_equal(self.entities, other.entities):
            return False
        return True

    def __hash__(self):
        return hash((self.kind, id(self.mesh), self.intorder, self.nitems, self.nqp))

    def __repr__(self):
        items = {"cell": "elements", "facet": "facets" + (", side 1" if self.side else ""), "edge": "edges"}[self.kind]
        return (f"{self.kind} quadrature on {type(self.mesh).__name__} (id {id(self.mesh):#x}), "
                f"{self.nitems} {items}, intorder {self.intorder}, {self.nqp} points")


# ------------------------------------------------------- QuadratureField --

def _readonly(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    a.flags.writeable = False
    return a


class QuadratureField(np.ndarray):
    """Values at the quadrature points of a basis, shape ``(..., nelems,
    nqp)`` as scikit-fem's ``DiscreteField``.

    ``QuadratureField(values, basis)`` ties an array to the quadrature of
    ``basis`` (checked when it is passed to a form or to ``project``);
    ``grad=`` and ``hess=`` attach derivatives; ``.grad``/``.hess`` raise
    ``AttributeError`` when unknown. It is an array itself: there is no
    ``.value`` (deprecated for ``DiscreteField`` in scikit-fem master).
    NumPy operations and indexing return plain ``ndarray`` objects, which
    can be passed back to forms (they are checked by shape only).

    Memory: the data are ``float64``; a P2 tetrahedral mesh with 1M elements,
    14 points and a 3x3 tensor already takes 1 GB, a fourth-order tensor
    (81 components) 9 GB. Passing an array to ``assemble`` copies it once
    (unless it is read-only, as materialized results are)."""

    def __new__(cls, value, basis=None, grad=None, hess=None, signature=None):
        obj = np.asarray(value, dtype=np.float64).view(cls)
        sig = signature if signature is not None else (basis._qsig if basis is not None else None)
        if sig is not None and obj.shape[-2:] != (sig.nitems, sig.nqp):
            raise ValueError(
                f"quadrature data of shape {obj.shape} does not end with (nelems, nqp) = "
                f"({sig.nitems}, {sig.nqp}) of the basis")
        obj._sig = sig
        obj._grad = grad
        obj._hess = hess
        obj._source = None
        return obj

    def __array_finalize__(self, obj):
        # views (reshape, transpose, ...) are not tied to a quadrature
        self._sig = None
        self._grad = None
        self._hess = None
        self._source = None

    def __array_wrap__(self, out_arr, context=None, return_scalar=False):
        # results of NumPy operations are plain arrays, as in scikit-fem
        out = np.asarray(out_arr)
        return out[()] if return_scalar else out

    def __getitem__(self, key):
        return self.view(np.ndarray)[key]

    def __reduce__(self):
        return (np.asarray, (self.view(np.ndarray),))

    @property
    def signature(self):
        """The :class:`QuadratureSignature`, or ``None`` for data that are
        checked by shape only."""
        return self._sig

    @property
    def grad(self):
        if self._grad is None and self._source is not None and self._source.is_dof_field:
            self._grad = self._source.grad
        if self._grad is None:
            raise AttributeError(
                "this QuadratureField has no gradient: it was not interpolated from a DOF vector "
                "(pass grad= to QuadratureField, or interpolate a DOF vector with basis.interpolate(x))")
        return self._grad

    @property
    def hess(self):
        if self._hess is None:
            raise AttributeError("second derivatives are not available for this QuadratureField")
        return self._hess

    def __repr__(self):
        where = repr(self._sig) if self._sig is not None else "not tied to a basis"
        attrs = [a for a in ("grad", "hess") if getattr(self, "_" + a) is not None]
        extra = f", attributes: {', '.join(attrs)}" if attrs else ""
        return f"QuadratureField(shape={self.shape}, {where}{extra})"

    __str__ = __repr__


# ------------------------------------------------------------------ nodes --

class _DofLeaf:
    """A basis and a (copied) DOF vector, or a lazy vector."""

    def __init__(self, basis, x):
        self.basis = basis
        self.x = x
        self._cache = {}

    def values(self):
        from .lazy import evaluate
        x = np.ascontiguousarray(evaluate(self.x), dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("fields must be 1D dof vectors")
        return x

    def eval(self, what, comp):
        key = (what, comp)
        if key not in self._cache:
            b = self.basis
            vec, vdim, _ = b._components()[comp]
            raw = b._core.eval_quadrature(self.values(), what, comp)
            STATS["materialized"] += 1
            lead = ((vdim,) if vec else ()) + ((b.mesh._gdim,) if what == "grad" else ())
            self._cache[key] = _readonly(raw.reshape(lead + raw.shape[1:]))
        return self._cache[key]


class _ExprNode:
    """A form-language callable ``f(w)`` with its classified arguments."""

    def __init__(self, fn, basis, args):
        self.fn = fn
        self.basis = basis
        self.args = args
        self._compiled = {}
        self._shape = None
        self._value = None

    def trace(self):
        """The expression with fresh placeholders (for its shape)."""
        col = Collector(self.basis)
        key, build = col.bind(self.args)
        return col.trace(self, build)

    def shape(self):
        if self._shape is None:
            self._shape = self.trace().shape
        return self._shape

    def materialize(self):
        if self._value is None:
            b = self.basis
            col = Collector(b)
            key, build = col.bind(self.args)
            ckey = (b._kind, b.mesh._dim, b.mesh._gdim, key)
            hit = self._compiled.get(ckey)
            if hit is None:
                expr = col.trace(self, build)
                nodes, root = serialize(expr)
                hit = (_core.compile_form(nodes, root, "pointwise"), expr.shape)
                self._compiled[ckey] = hit
            compiled, shape = hit
            raw = _core.evaluate_pointwise(compiled, b._core, col.fields_arg(), col.qdata_arg())
            STATS["materialized"] += 1
            self._shape = shape
            self._value = _readonly(raw.reshape(tuple(shape) + raw.shape[1:]))
        return self._value


# ------------------------------------------------------------------ Field --

class Field:
    """A field at the quadrature points of a basis, evaluated lazily.

    Returned by ``basis.interpolate(x)`` (a DOF vector: ``is_dof_field``,
    with ``.grad``) and ``basis.interpolate(f, **w)`` (an expression of the
    form language, ``f(w)``). Pass it to ``assemble`` as a keyword argument
    for the compiled (lazy) path; ``.value``, ``np.asarray(field)`` and NumPy
    arithmetic evaluate it at the quadrature points of its basis and return
    arrays of shape ``(..., nelems, nqp)``.

    A ``Field`` is not an ``ndarray`` (scikit-fem's ``DiscreteField`` is):
    use ``field.value`` or ``np.asarray(field)`` for array methods."""

    __array_priority__ = 20

    def __init__(self, node, comp=0):
        self._node = node
        self._comp = comp
        self._qf = None

    # -- kind ------------------------------------------------------------
    @property
    def is_dof_field(self):
        """True for an interpolated DOF vector, False for an expression."""
        return isinstance(self._node, _DofLeaf)

    @property
    def dofs(self):
        """The DOF vector (of the whole basis) of a DOF field; ``None`` for
        expressions."""
        return self._node.values() if self.is_dof_field else None

    @property
    def basis(self):
        return self._node.basis

    @property
    def signature(self):
        return self.basis._qsig

    def _kind(self):
        return "a DOF-vector Field" if self.is_dof_field else "an expression Field"

    # -- shape -----------------------------------------------------------
    @property
    def shape(self):
        b = self.basis
        if self.is_dof_field:
            vec, vdim, _ = b._components()[self._comp]
            lead = (vdim,) if vec else ()
        else:
            lead = tuple(self._node.shape())
        return lead + (b.nelems, b.nqp)

    @property
    def ndim(self):
        return len(self.shape)

    # -- values ----------------------------------------------------------
    @property
    def value(self):
        """The values at the quadrature points, a :class:`QuadratureField`
        (read-only; ``.copy()`` it to modify)."""
        if self._qf is None:
            if self.is_dof_field:
                raw = self._node.eval("value", self._comp)
            else:
                raw = self._node.materialize()
            qf = QuadratureField(raw, signature=self.signature)
            qf._source = self
            self._qf = qf
        return self._qf

    @property
    def grad(self):
        if not self.is_dof_field:
            raise AttributeError(
                "gradients of expression Fields are not available (they would need second "
                "derivatives of the fields inside); take grad() inside the expression instead, "
                "or project the field onto a basis first (basis.project(field)) and interpolate "
                "the result")
        return QuadratureField(self._node.eval("grad", self._comp), signature=self.signature)

    @property
    def hess(self):
        raise AttributeError(
            f"second derivatives at quadrature points are not available for {self.basis.elem!r}")

    def __array__(self, dtype=None, copy=None):
        v = np.asarray(self.value)
        if dtype is not None and v.dtype != dtype:
            return v.astype(dtype)
        if copy:
            return v.copy()
        return v

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if any(isinstance(i, Expr) for i in inputs):
            return NotImplemented
        inputs = tuple(np.asarray(i) if isinstance(i, Field) else i for i in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(np.asarray(o) if isinstance(o, Field) else o for o in kwargs["out"])
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __len__(self):
        return self.shape[0]

    def __bool__(self):
        raise TypeError("the truth value of a Field is ambiguous")

    def _binop(op, reflected=False):
        def f(self, other):
            if isinstance(other, Expr):
                raise TypeError(
                    "a Field cannot be combined with form expressions directly; pass it to "
                    "assemble as a keyword argument and use w.<name> inside the form")
            ufunc = getattr(np, op)
            a = np.asarray(self)
            return ufunc(other, a) if reflected else ufunc(a, other)
        return f

    __add__ = _binop("add")
    __radd__ = _binop("add", True)
    __sub__ = _binop("subtract")
    __rsub__ = _binop("subtract", True)
    __mul__ = _binop("multiply")
    __rmul__ = _binop("multiply", True)
    __truediv__ = _binop("true_divide")
    __rtruediv__ = _binop("true_divide", True)
    __pow__ = _binop("power")
    __rpow__ = _binop("power", True)
    __matmul__ = _binop("matmul")
    __rmatmul__ = _binop("matmul", True)
    del _binop

    def __neg__(self):
        return -np.asarray(self)

    def __pos__(self):
        return np.asarray(self)

    def __abs__(self):
        return np.abs(np.asarray(self))

    def __repr__(self):
        b = self.basis
        if self.is_dof_field:
            comp = f", component {self._comp}" if len(b._components()) > 1 else ""
            return f"Field(dofs on {b.elem!r}{comp}, N={b.N})"
        names = ", ".join(self._node.args) or "no arguments"
        state = "materialized" if self._node._value is not None else "not materialized"
        return f"Field(expr shape={tuple(self._node.shape())} of {names} on {b.elem!r}, {state})"


def dof_fields(basis, x):
    """``basis.interpolate(x)``: one Field per component."""
    leaf = _DofLeaf(basis, x)
    n = len(basis._components())
    fields = tuple(Field(leaf, c) for c in range(n))
    return fields if n > 1 else fields[0]


def require_dofs(x, what):
    """DOF vectors where an expression Field is not acceptable."""
    if isinstance(x, Field):
        if not x.is_dof_field:
            raise TypeError(
                f"{what} needs a DOF vector, got {x._kind()} ({x!r}); pass the DOF vector itself "
                "(or project the expression onto a basis with basis.project(field))")
        return x.dofs
    if isinstance(x, tuple) and x and all(isinstance(c, Field) for c in x):
        return require_dofs(x[0], what)
    return x


# --------------------------------------------------- argument classification --

def _is_lazy_vector(v):
    from .lazy import LazyVector
    return isinstance(v, LazyVector)


def normalize_arg(name, val, default, copy=True):
    """Classify a form argument (shared by ``assemble`` and
    ``interpolate``). Returns a number, a small constant array, a
    :class:`Field` (or tuple of them), a :class:`QuadratureField` or a
    quadrature-shaped ``ndarray``. Arrays are copied (``copy=True``) unless
    they are read-only.

    The rule for 1D arrays (and lists): length ``default.N`` -> the DOF
    vector of a field on ``default`` (``default.interpolate(x)``); otherwise
    a constant vector of at most 9 entries; otherwise an error."""
    if isinstance(val, (Field, numbers.Number)):
        return val
    if isinstance(val, tuple) and val and all(isinstance(v, Field) for v in val):
        return val
    if _is_lazy_vector(val):
        return dof_fields(default, val) if default is not None else val
    if isinstance(val, (list, tuple)):
        val = np.asarray(val, dtype=np.float64)
    if isinstance(val, QuadratureField):
        if val._sig is None:
            val = val.view(np.ndarray)
        else:
            if copy and val.flags.writeable:
                c = QuadratureField(np.array(val.view(np.ndarray), dtype=np.float64, copy=True), signature=val._sig)
                c._grad, c._hess, c._source = val._grad, val._hess, val._source
                return c
            return val
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return float(val)
        if val.ndim == 1:
            n = default.N if default is not None else None
            if n is not None and len(val) == n:
                return dof_fields(default, np.array(val, dtype=np.float64))
            if val.size <= 9:
                return np.array(val, dtype=np.float64)
            raise ValueError(
                f"form parameter '{name}' is a 1D array of length {len(val)}, which is neither the DOF "
                f"count N={n} of the basis nor a constant vector (at most 9 entries); for a DOF vector "
                "of another basis pass other_basis.interpolate(y), for values at quadrature points pass "
                "an array of shape (..., nelems, nqp)")
        if copy and val.flags.writeable:
            return np.array(val, dtype=np.float64, copy=True)
        return np.ascontiguousarray(val, dtype=np.float64)
    raise TypeError(
        f"unsupported form parameter '{name}' ({type(val).__name__}); pass numbers, small constant "
        "arrays, DOF vectors, basis.interpolate(...) fields or arrays of shape (..., nelems, nqp)")


def normalize_args(params, default, copy=True):
    return {k: normalize_arg(k, v, default, copy) for k, v in params.items()}


class _QDataExpr(Expr):
    """Quadrature data inside a form (``.grad`` when it was given)."""

    __slots__ = ("_g", "_name")

    def __init__(self, idx, shape, grad, name):
        Expr.__init__(self, "qdata", ints=[idx], shape=shape)
        self._g = grad
        self._name = name

    @property
    def value(self):
        return self

    @property
    def grad(self):
        if self._g is None:
            raise TypeError(
                f"quadrature data '{self._name}' has no gradient; pass a Field from "
                "basis.interpolate(x) (or a QuadratureField with grad=) to use grad()")
        return self._g


class _NoGradExpr(Expr):
    """An inlined expression Field: ``grad()`` of it is an error."""

    __slots__ = ("_name",)

    def __init__(self, e, name):
        Expr.__init__(self, "gather", [e], ints=range(max(e.size, 1)), shape=e.shape)
        self._name = name

    @property
    def grad(self):
        raise TypeError(
            f"'{self._name}' is an expression Field; gradients of expression Fields are not "
            "available: write grad() of its arguments inside the expression, or project it first")


class Collector:
    """Fields and quadrature arrays of one assembly (or one materialization)
    on ``vbasis``. ``bind`` assigns their indices in a fixed traversal order
    and returns a cache key describing the structure (roles, element specs,
    shapes and the callables of inlined expressions, never values) and a
    builder of the ``w`` values used when the form is traced."""

    def __init__(self, vbasis):
        self.vbasis = vbasis
        self.fields = []
        self.qdata = []
        self._fidx = {}

    def field(self, leaf):
        i = self._fidx.get(id(leaf))
        if i is None:
            i = len(self.fields)
            self._fidx[id(leaf)] = i
            self.fields.append(leaf)
        return i

    def qarray(self, a):
        self.qdata.append(a)
        return len(self.qdata) - 1

    def fields_arg(self):
        return [(f.basis._core, f.values()) for f in self.fields]

    def qdata_arg(self):
        out = []
        for a in self.qdata:
            a = np.ascontiguousarray(a, dtype=np.float64)
            ncomp = int(np.prod(a.shape[:-2], dtype=int))
            out.append((a.reshape(-1), ncomp))
        return out

    def trace(self, node, build):
        from .forms import FormExtraParams
        vb = self.vbasis
        w = FormExtraParams(vb.mesh._gdim, vb._kind, build(), vb.mesh._dim)
        out = node.fn(w)
        if isinstance(out, (tuple, list)) and out and all(isinstance(o, Expr) for o in out):
            out = as_expr(list(out))
        return as_expr(out)

    def bind(self, params):
        keys, builds = [], []
        for name, val in params.items():
            k, b = self._add(name, val)
            keys.append((name, k))
            builds.append((name, b))
        return tuple(keys), (lambda: {n: b() for n, b in builds})

    def _check_mesh(self, name, basis):
        if basis.mesh is not self.vbasis.mesh:
            raise ValueError(f"field '{name}' lives on a different mesh")

    def _add(self, name, val):
        vb = self.vbasis
        dim = vb.mesh._gdim
        if isinstance(val, numbers.Number):
            v = float(val)
            return ("const", v), (lambda: v)
        if isinstance(val, tuple):
            parts = [self._add(name, v) for v in val]
            return ("tuple", tuple(p[0] for p in parts)), (lambda: tuple(p[1]() for p in parts))
        if isinstance(val, Field):
            if val.is_dof_field:
                leaf = val._node
                self._check_mesh(name, leaf.basis)
                fidx = self.field(leaf)
                c = val._comp
                vec, vdim, spec = leaf.basis._components()[c]
                pr = leaf.basis._provides()[c]
                return (("field", fidx, leaf.basis.elem.spec, c),
                        lambda: FunctionExpr("field", c, vdim, dim, vec, field=fidx, provides=pr))
            node = val._node
            self._check_mesh(name, node.basis)
            if node.basis._qsig != vb._qsig:
                raise ValueError(
                    f"expression Field '{name}' was created on a different quadrature "
                    f"({node.basis._qsig!r}) than the basis being assembled ({vb._qsig!r}); "
                    "create it on a basis with the same quadrature (intorder), or project it "
                    "(basis.project(field))")
            # inline: the expression joins the consuming form's DAG (its fields
            # and arrays are added to this collector)
            key, build = self.bind(node.args)
            return (("expr", node.fn, key),
                    lambda: _NoGradExpr(self.trace(node, build), name))
        if isinstance(val, QuadratureField) and val._sig is not None:
            if val._sig != vb._qsig:
                raise ValueError(
                    f"quadrature data '{name}' was created on a different quadrature ({val._sig!r}) "
                    f"than the basis being assembled ({vb._qsig!r}); materialize it on the right "
                    "basis or project it (basis.project)")
            if val._grad is not None or (val._source is not None and val._source.is_dof_field):
                g = val._grad if val._grad is not None else val._source
                if isinstance(g, Field):
                    leaf = g._node
                    fidx = self.field(leaf)
                    c = g._comp
                    vec, vdim, _ = leaf.basis._components()[c]
                    gk = ("fieldgrad", fidx, leaf.basis.elem.spec, c)
                    gb = lambda: FunctionExpr("field", c, vdim, dim, vec, field=fidx).grad
                else:
                    gi = self.qarray(np.asarray(g))
                    gshape = np.shape(g)[:-2]
                    gk = ("qgrad", gi, gshape)
                    gb = lambda: Expr("qdata", ints=[gi], shape=gshape)
            else:
                gk, gb = None, (lambda: None)
            idx = self.qarray(val.view(np.ndarray))
            shape = val.shape[:-2]
            return (("qdata", idx, shape, gk), lambda: _QDataExpr(idx, shape, gb(), name))
        if isinstance(val, np.ndarray):
            if val.ndim >= 2 and val.shape[-2:] == (vb.nelems, vb.nqp):
                idx = self.qarray(val)
                shape = val.shape[:-2]
                return (("qdata", idx, shape, None), lambda: _QDataExpr(idx, shape, None, name))
            if val.size <= 9:
                a = np.array(val, dtype=np.float64)
                return (("array", tuple(a.ravel()), a.shape), lambda: as_expr(a))
            raise ValueError(
                f"form parameter '{name}' has shape {val.shape}, which does not end with "
                f"(nelems, nqp) = ({vb.nelems}, {vb.nqp}) of the basis being assembled")
        raise TypeError(f"unsupported form parameter '{name}' ({type(val).__name__})")
