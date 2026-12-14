"""Symbolic tensor expressions used inside forms.

Forms are ordinary Python functions in the scikit-fem style. They are called
once with symbolic arguments; the resulting expression tree is sent to the Rust
form compiler. Only a handful of primitive operations exist (elementwise
arithmetic, gather, stack, sum, unary functions); everything in
:mod:`skfemx.helpers` is built from these.
"""

import numbers

import numpy as np

from . import _core

_FUNC_IDS = {name: i for i, name in enumerate(_core.func_names())}
_UFUNCS = {
    np.sin: "sin", np.cos: "cos", np.tan: "tan", np.exp: "exp", np.log: "log",
    np.sqrt: "sqrt", np.abs: "abs", np.absolute: "abs", np.tanh: "tanh",
    np.sinh: "sinh", np.cosh: "cosh", np.arctan: "arctan", np.sign: "sign",
    np.arcsin: "arcsin", np.arccos: "arccos",
}
_BINARY_UFUNCS = {
    np.add: "add", np.subtract: "sub", np.multiply: "mul",
    np.divide: "div", np.true_divide: "div", np.power: "pow",
}


class Expr:
    """A symbolic tensor-valued expression evaluated at quadrature points."""

    __array_priority__ = 1000
    __slots__ = ("op", "args", "ints", "floats", "shape", "__weakref__")

    def __init__(self, op, args=(), ints=(), floats=(), shape=()):
        self.op = op
        self.args = tuple(args)
        self.ints = tuple(int(i) for i in ints)
        self.floats = tuple(float(f) for f in floats)
        self.shape = tuple(int(s) for s in shape)

    # -- basic properties ---------------------------------------------------
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return int(np.prod(self.shape, dtype=int))

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of a scalar expression")
        return self.shape[0]

    def __iter__(self):
        if not self.shape:
            raise TypeError("cannot iterate over a scalar expression")
        for i in range(self.shape[0]):
            yield self[i]

    def __repr__(self):
        return f"<Expr {self.op} shape={self.shape}>"

    def __bool__(self):
        raise TypeError(
            "symbolic expressions have no truth value; "
            "use np.sign/np.abs-based formulas instead of if-statements"
        )

    # -- indexing -----------------------------------------------------------
    def __getitem__(self, idx):
        pos = np.arange(self.size).reshape(self.shape)[idx]
        pos = np.asarray(pos)
        if pos.shape == () and self.shape == ():
            return self
        return Expr("gather", [self], ints=pos.ravel(), shape=pos.shape)

    @property
    def T(self):
        return transpose(self)

    # -- arithmetic ---------------------------------------------------------
    def __add__(self, o):
        return _binary("add", self, o)

    def __radd__(self, o):
        return _binary("add", o, self)

    def __sub__(self, o):
        return _binary("sub", self, o)

    def __rsub__(self, o):
        return _binary("sub", o, self)

    def __mul__(self, o):
        return _binary("mul", self, o)

    def __rmul__(self, o):
        return _binary("mul", o, self)

    def __truediv__(self, o):
        return _binary("div", self, o)

    def __rtruediv__(self, o):
        return _binary("div", o, self)

    def __pow__(self, o):
        return _binary("pow", self, o)

    def __rpow__(self, o):
        return _binary("pow", o, self)

    def __neg__(self):
        return Expr("neg", [self], shape=self.shape)

    def __pos__(self):
        return self

    def __abs__(self):
        return func("abs", self)

    def __matmul__(self, o):
        from .helpers import mul
        return mul(self, o)

    def sum(self):
        return Expr("sum", [self], shape=())

    # -- numpy interoperability ---------------------------------------------
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented
        if ufunc in _UFUNCS and len(inputs) == 1:
            return func(_UFUNCS[ufunc], inputs[0])
        if ufunc in _BINARY_UFUNCS and len(inputs) == 2:
            return _binary(_BINARY_UFUNCS[ufunc], inputs[0], inputs[1])
        if ufunc in (np.maximum, np.minimum) and len(inputs) == 2:
            # max/min via |a - b|: differentiable a.e., derivative uses sign()
            a, b = as_expr(inputs[0]), as_expr(inputs[1])
            d = func("abs", a - b)
            return 0.5 * (a + b + d) if ufunc is np.maximum else 0.5 * (a + b - d)
        if ufunc is np.negative:
            return -as_expr(inputs[0])
        if ufunc is np.square:
            x = as_expr(inputs[0])
            return x * x
        raise TypeError(f"numpy function {ufunc.__name__} is not supported in forms")

    def __array_function__(self, f, types, args, kwargs):
        if f is np.sum and kwargs.get("axis") is None:
            return as_expr(args[0]).sum()
        if f is np.transpose:
            return transpose(as_expr(args[0]))
        if f is np.trace:
            from .helpers import trace
            return trace(as_expr(args[0]))
        if f in (np.array, np.asarray, np.stack):
            return stack(list(args[0]))
        raise TypeError(f"numpy function {f.__name__} is not supported in forms")


def as_expr(x):
    """Convert numbers / nested sequences / arrays into expressions."""
    if isinstance(x, Expr):
        return x
    if isinstance(x, numbers.Number):
        return Expr("const", floats=[float(x)])
    if isinstance(x, np.ndarray) and x.dtype != object:
        if x.ndim == 0:
            return Expr("const", floats=[float(x)])
        return stack([as_expr(xi) for xi in x])
    if isinstance(x, (list, tuple, np.ndarray)):
        return stack([as_expr(xi) for xi in x])
    raise TypeError(f"cannot use object of type {type(x).__name__} in a form")


def stack(items):
    items = [as_expr(i) for i in items]
    if not items:
        raise ValueError("cannot stack an empty list")
    shape = items[0].shape
    if any(i.shape != shape for i in items):
        raise ValueError("stacked expressions must have equal shapes")
    return Expr("stack", items, shape=(len(items),) + shape)


def _binary(op, a, b):
    a, b = as_expr(a), as_expr(b)
    if a.shape == b.shape or b.shape == ():
        shape = a.shape
    elif a.shape == ():
        shape = b.shape
    else:
        raise ValueError(
            f"shape mismatch in '{op}': {a.shape} and {b.shape}; "
            "use dot/ddot/mul from skfemx.helpers for contractions"
        )
    return Expr(op, [a, b], shape=shape)


def func(name, x):
    x = as_expr(x)
    return Expr("func", [x], ints=[_FUNC_IDS[name]], shape=x.shape)


def transpose(x):
    x = as_expr(x)
    if x.ndim != 2:
        raise ValueError("transpose requires a matrix")
    m, n = x.shape
    pos = np.arange(m * n).reshape(m, n).T
    return Expr("gather", [x], ints=pos.ravel(), shape=(n, m))


class FunctionExpr(Expr):
    """Trial/test function or interpolated field: acts as its value and
    carries ``.grad`` (and ``.value``), like skfem's DiscreteField.

    ``.div``/``.curl`` are set for elements that provide them directly
    (H(div)/H(curl) elements, ``Element.provides``); otherwise they are
    ``None`` and the helpers form them from the gradient. ``dim`` is the
    number of gradient components (the geometric dimension)."""

    __slots__ = ("grad", "div", "curl", "role", "comp")

    def __init__(self, role, comp, vdim, dim, vector, field=None, provides=()):
        op = role if field is None else "field"
        pre = [] if field is None else [field]
        vshape = (vdim,) if vector else ()
        Expr.__init__(self, op, ints=pre + [comp, 0], shape=vshape)
        self.grad = Expr(op, ints=pre + [comp, 1], shape=vshape + (dim,))
        self.div = Expr(op, ints=pre + [comp, 2], shape=()) if "div" in provides else None
        self.curl = Expr(op, ints=pre + [comp, 3], shape=(3,) if dim == 3 else ()) if "curl" in provides else None
        self.role = role
        self.comp = comp

    @property
    def value(self):
        return Expr(self.op, ints=self.ints, shape=self.shape)

    def __repr__(self):
        return f"<{self.role} function, component {self.comp}, shape={self.shape}>"


def serialize(root):
    """Topologically ordered node list for the Rust compiler."""
    index = {}
    nodes = []
    stack_ = [(root, False)]
    while stack_:
        node, expanded = stack_.pop()
        if id(node) in index:
            continue
        if expanded:
            index[id(node)] = len(nodes)
            nodes.append(
                (node.op, [index[id(a)] for a in node.args], list(node.ints), list(node.floats), list(node.shape))
            )
        else:
            stack_.append((node, True))
            for a in node.args:
                if id(a) not in index:
                    stack_.append((a, False))
    return nodes, index[id(root)]
