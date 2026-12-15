"""Sampling of meshes and finite element fields for visualization.

A port of scikit-fem's ``skfem.visuals.data`` (BSD-3-Clause) on top of the
Rust core: :func:`sample` subdivides the reference element ``nrefs`` times
(with exactly scikit-fem's subdivision, so that the payloads agree), maps the
points to every element and evaluates the fields there (in Rust,
``Basis.sample``). The points are stored per element, i.e. discontinuously;
coincident points share an index in :attr:`VisData.weld`.
:meth:`VisData.to_dict` is the input of the web viewer.
"""

import base64
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np

from .. import _core

logger = logging.getLogger(__name__)

# --- reference cells (scikit-fem's refdoms) ----------------------------------

_REF = {
    "line": dict(p=[[0.0, 1.0]], t=[[0], [1]], facets=None, edges=None),
    "tri": dict(p=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t=[[0], [1], [2]],
                facets=[[0, 1], [1, 2], [0, 2]], edges=None),
    "quad": dict(p=[[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]], t=[[0], [1], [2], [3]],
                 facets=[[0, 1], [1, 2], [2, 3], [0, 3]], edges=None),
    "tet": dict(p=[[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                t=[[0], [1], [2], [3]],
                facets=[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
                edges=[[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]]),
    "hex": dict(p=np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
                            [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float).T,
                t=[[i] for i in range(8)],
                facets=[[0, 1, 4, 2], [0, 2, 6, 3], [0, 3, 5, 1], [2, 4, 7, 6], [1, 5, 7, 4], [3, 6, 7, 5]],
                edges=[[0, 1], [0, 2], [0, 3], [1, 4], [1, 5], [2, 4], [2, 6], [3, 5], [3, 6],
                       [4, 7], [5, 7], [6, 7]]),
}

_MESH_NAMES = {"line": "MeshLine1", "tri": "MeshTri1", "quad": "MeshQuad1", "tet": "MeshTet1", "hex": "MeshHex1"}
_LINEAR_ELEMS = {"line": "ElementLineP1", "tri": "ElementTriP1", "quad": "ElementQuad1", "tet": "ElementTetP1", "hex": "ElementHex1"}
_DIM = {"line": 1, "tri": 2, "quad": 2, "tet": 3, "hex": 3}


def _entities(t, indices):
    """scikit-fem's ``Mesh.build_entities``: sorted unique entities, t2e."""
    t = np.asarray(t)
    ix = np.hstack([t[i] for i in indices])
    s, inv = np.unique(np.sort(ix, axis=0), axis=1, return_inverse=True)
    return s, inv.reshape(len(indices), t.shape[1])


class _Sub:
    """A small linear mesh (scikit-fem's refined reference mesh)."""

    def __init__(self, kind, p, t):
        self.kind = kind
        self.p = np.asarray(p, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.int64)
        if kind == "tri":  # MeshTri1 has sort_t=True
            self.t = np.sort(self.t, axis=0)

    @property
    def facets(self):
        return _entities(self.t, _REF[self.kind]["facets"])[0]

    @property
    def t2f(self):
        return _entities(self.t, _REF[self.kind]["facets"])[1]

    @property
    def edges(self):
        return _entities(self.t, _REF[self.kind]["edges"])[0]

    @property
    def t2e(self):
        return _entities(self.t, _REF[self.kind]["edges"])[1]

    def boundary_facets(self):
        t2f = self.t2f
        counts = np.bincount(t2f.ravel(), minlength=self.facets.shape[1])
        return np.nonzero(counts == 1)[0]

    def refined(self):
        """scikit-fem's ``_uniform`` refinement of each mesh type."""
        p, t, k = self.p, self.t, self.kind
        sz = p.shape[1]
        if k == "line":
            mid = np.arange(t.shape[1]) + sz
            return _Sub(k, np.hstack((p, p[:, t].mean(axis=1))),
                        np.hstack((np.vstack((t[0], mid)), np.vstack((mid, t[1])))))
        if k == "tri":
            t2f = self.t2f + sz
            return _Sub(k, np.hstack((p, p[:, self.facets].mean(axis=1))), np.hstack((
                np.vstack((t[0], t2f[0], t2f[2])),
                np.vstack((t[1], t2f[0], t2f[1])),
                np.vstack((t[2], t2f[2], t2f[1])),
                np.vstack((t2f[0], t2f[1], t2f[2])),
            )))
        if k == "quad":
            t2f = self.t2f
            mid = np.arange(t.shape[1]) + np.max(t2f) + sz + 1
            return _Sub(k, np.hstack((p, p[:, self.facets].mean(axis=1), p[:, t].mean(axis=1))), np.hstack((
                np.vstack((t[0], t2f[0] + sz, mid, t2f[3] + sz)),
                np.vstack((t2f[0] + sz, t[1], t2f[1] + sz, mid)),
                np.vstack((mid, t2f[1] + sz, t[2], t2f[2] + sz)),
                np.vstack((t2f[3] + sz, mid, t2f[2] + sz, t[3])),
            )))
        if k == "tet":
            t2e = self.t2e + sz
            newp = np.hstack((p, p[:, self.edges].mean(axis=1)))
            d1 = (newp[0, t2e[2]] - newp[0, t2e[4]]) ** 2 + (newp[1, t2e[2]] - newp[1, t2e[4]]) ** 2
            d2 = (newp[0, t2e[1]] - newp[0, t2e[3]]) ** 2 + (newp[1, t2e[1]] - newp[1, t2e[3]]) ** 2
            d3 = (newp[0, t2e[0]] - newp[0, t2e[5]]) ** 2 + (newp[1, t2e[0]] - newp[1, t2e[5]]) ** 2
            I1, I2, I3 = d1 < d2, d1 < d3, d2 < d3
            c1, c2, c3 = I1 * I2, (~I1) * I3, (~I2) * (~I3)
            return _Sub(k, newp, np.hstack((
                np.vstack((t[0], t2e[0], t2e[2], t2e[3])),
                np.vstack((t[1], t2e[0], t2e[1], t2e[4])),
                np.vstack((t[2], t2e[1], t2e[2], t2e[5])),
                np.vstack((t[3], t2e[3], t2e[4], t2e[5])),
                np.vstack((t2e[2, c1], t2e[4, c1], t2e[0, c1], t2e[1, c1])),
                np.vstack((t2e[1, c2], t2e[3, c2], t2e[0, c2], t2e[4, c2])),
                np.vstack((t2e[0, c3], t2e[5, c3], t2e[1, c3], t2e[4, c3])),
                np.vstack((t2e[2, c1], t2e[4, c1], t2e[0, c1], t2e[3, c1])),
                np.vstack((t2e[1, c2], t2e[3, c2], t2e[4, c2], t2e[5, c2])),
                np.vstack((t2e[0, c3], t2e[5, c3], t2e[4, c3], t2e[3, c3])),
                np.vstack((t2e[2, c1], t2e[4, c1], t2e[1, c1], t2e[5, c1])),
                np.vstack((t2e[1, c2], t2e[3, c2], t2e[5, c2], t2e[2, c2])),
                np.vstack((t2e[0, c3], t2e[5, c3], t2e[3, c3], t2e[2, c3])),
                np.vstack((t2e[2, c1], t2e[4, c1], t2e[3, c1], t2e[5, c1])),
                np.vstack((t2e[1, c2], t2e[3, c2], t2e[2, c2], t2e[0, c2])),
                np.vstack((t2e[0, c3], t2e[5, c3], t2e[2, c3], t2e[1, c3])),
            )))
        # hex
        t2e = self.t2e + sz
        t2f = self.t2f + np.max(t2e) + 1
        mid = np.arange(t.shape[1]) + np.max(t2f) + 1
        newp = np.hstack((p, 0.5 * np.sum(p[:, self.edges], axis=1), 0.25 * np.sum(p[:, self.facets], axis=1),
                          0.125 * np.sum(p[:, t], axis=1)))
        return _Sub(k, newp, np.hstack((
            np.vstack((t[0], t2e[0], t2e[1], t2e[2], t2f[0], t2f[2], t2f[1], mid)),
            np.vstack((t2e[0], t[1], t2f[0], t2f[2], t2e[3], t2e[4], mid, t2f[4])),
            np.vstack((t2e[1], t2f[0], t[2], t2f[1], t2e[5], mid, t2e[6], t2f[3])),
            np.vstack((t2e[2], t2f[2], t2f[1], t[3], mid, t2e[7], t2e[8], t2f[5])),
            np.vstack((t2f[0], t2e[3], t2e[5], mid, t[4], t2f[4], t2f[3], t2e[9])),
            np.vstack((t2f[2], t2e[4], mid, t2e[7], t2f[4], t[5], t2f[5], t2e[10])),
            np.vstack((t2f[1], mid, t2e[6], t2e[8], t2f[3], t2f[5], t[6], t2e[11])),
            np.vstack((mid, t2f[4], t2f[3], t2f[5], t2e[9], t2e[10], t2e[11], t[7])),
        )))


def _refdom(kind):
    return _Sub(kind, _REF[kind]["p"], _REF[kind]["t"])


def _subdivision(kind, nrefs):
    R = _refdom(kind)
    for _ in range(int(nrefs)):
        R = R.refined()
    return R


def _subdivision_edges(kind, R):
    """Edges of the subdivision lying on the edges of the reference cell."""
    dim = _DIM[kind]
    if dim == 1:
        return np.zeros((2, 0), dtype=np.int64)
    if dim == 2:
        return R.facets[:, R.boundary_facets()]
    E = R.edges
    ref = _refdom(kind)
    ref_e = np.array(_REF[kind]["edges"]).T
    A, B = ref.p[:, ref_e[0]], ref.p[:, ref_e[1]]
    keep = np.zeros(E.shape[1], dtype=bool)
    for k in range(A.shape[1]):
        a, d = A[:, k:k + 1], B[:, k:k + 1] - A[:, k:k + 1]
        ok = np.ones(E.shape[1], dtype=bool)
        for end in (0, 1):
            q = R.p[:, E[end]] - a
            s = (d[:, 0] @ q) / (d[:, 0] @ d[:, 0])
            r = q - d * s
            ok &= (np.linalg.norm(r, axis=0) < 1e-9) & (s > -1e-9) & (s < 1 + 1e-9)
        keep |= ok
    return E[:, keep]


def _cyclic(P, idx):
    """Order the vertices ``idx`` of a planar polygon cyclically."""
    idx = np.asarray(idx)
    Q = P[:, idx]
    D = Q - Q.mean(axis=1, keepdims=True)
    if P.shape[0] == 2:
        u, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    else:
        n = np.cross(D[:, 0], D[:, 1])
        if np.linalg.norm(n) < 1e-12:
            n = np.cross(D[:, 0], D[:, 2])
        n = n / np.linalg.norm(n)
        u = D[:, 0] / np.linalg.norm(D[:, 0])
        v = np.cross(n, u)
    ang = np.arctan2(v @ D, u @ D)
    return [int(idx[i]) for i in np.argsort(ang)]


def _degree(maxdeg, kind):
    """Rough polynomial degree of an element along an edge."""
    if kind in ("quad", "hex"):
        return int(np.ceil(maxdeg / _DIM[kind]))
    return int(maxdeg)


def _default_nrefs(degree):
    if degree <= 1:
        return 0
    if degree == 2:
        return 1
    if degree <= 4:
        return 2
    return 3


def _weld(P):
    """Index of the unique point for each (approximately) coincident point."""
    return _core.weld(np.ascontiguousarray(P, dtype=np.float64))


def _range(v):
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        return [0.0, 1.0]
    return [float(fin.min()), float(fin.max())]


@dataclass
class VisData:
    """Sampled mesh and fields, the input of the viewer (see scikit-fem).

    ``points`` ``(npoints, gdim)``: each element owns ``nloc`` consecutive
    points; ``cells`` ``(ncells, nverts)`` linear sub-cells, ``nsub`` per
    element; ``edges`` wireframe segments; ``weld`` the index of a unique
    point for each point; ``point_data`` field values per point.
    """

    points: np.ndarray
    cells: np.ndarray
    cell_type: str
    edges: np.ndarray
    element: np.ndarray
    weld: np.ndarray
    nloc: int
    nsub: int
    refpoints: np.ndarray
    point_data: Dict[str, np.ndarray] = field(default_factory=dict)
    field_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self):
        return int(self.refpoints.shape[0])

    @property
    def gdim(self):
        return int(self.points.shape[1])

    @property
    def npoints(self):
        return int(self.points.shape[0])

    @property
    def ncells(self):
        return int(self.cells.shape[0])

    @property
    def nelements(self):
        return int(self.points.shape[0] // self.nloc)

    @property
    def fields(self):
        return list(self.point_data)

    def scalar(self, name=None, component=None):
        """One scalar value per point (magnitude for vector fields)."""
        if name is None:
            if not self.point_data:
                raise ValueError("VisData has no fields.")
            name = self.fields[0]
        v = self.point_data[name]
        if v.ndim == 1:
            return v
        if component is None or component in ("mag", "magnitude"):
            return np.sqrt(np.sum(v ** 2, axis=1))
        return v[:, component]

    def to_mesh(self):
        """A discontinuous linear skfemx mesh of the sub-cells (2D/3D)."""
        from .. import mesh as _m
        cls = {"line": _m.MeshLine1, "tri": _m.MeshTri1, "quad": _m.MeshQuad1, "tet": _m.MeshTet1,
               "hex": _m.MeshHex1}[self.cell_type]
        return cls(np.ascontiguousarray(self.points.T), np.ascontiguousarray(self.cells.T))

    def save(self, filename, **kwargs):
        """Write the sampled mesh and fields (e.g. ``.vtu``) with skfemx.io."""
        from ..io import save
        pd = dict(self.point_data)
        pd.update(kwargs.pop("point_data", {}))
        save(self.to_mesh(), filename, point_data=pd, **kwargs)

    def to_dict(self, dtype=np.float32):
        """Compact JSON-serializable representation: base64-encoded
        little-endian buffers (``float32`` coordinates and values, ``int32``
        indices). The input format of the web viewer."""
        def b64(a, t):
            return base64.b64encode(
                np.ascontiguousarray(a, dtype=np.dtype(t).newbyteorder("<")).tobytes()).decode("ascii")

        fields = []
        for name, v in self.point_data.items():
            shape = tuple(self.field_shapes.get(name, v.shape[1:]))
            v2 = v.reshape(v.shape[0], -1)
            ncomp = v2.shape[1]
            item = {
                "name": name,
                "shape": list(shape),
                "ncomp": ncomp,
                "data": b64(v2, dtype),
                "range": [_range(v2[:, k]) for k in range(ncomp)],
            }
            if ncomp > 1:
                item["magrange"] = _range(np.sqrt(np.sum(v2 ** 2, axis=1)))
            fields.append(item)

        meta = dict(self.meta)
        ref = _refdom(self.cell_type)
        if self.dim == 2:
            meta["poly"] = _cyclic(ref.p, np.arange(self.cells.shape[1]))
        elif self.dim == 3:
            meta["faces"] = [_cyclic(ref.p, np.array(f)) for f in _REF[self.cell_type]["facets"]]

        return {
            "version": 1,
            "cell_type": self.cell_type,
            "dim": self.dim,
            "gdim": self.gdim,
            "nloc": self.nloc,
            "nsub": self.nsub,
            "nel": self.nelements,
            "nvc": int(self.cells.shape[1]),
            "points": b64(self.points, dtype),
            "cells": b64(self.cells, np.int32),
            "edges": b64(self.edges, np.int32),
            "weld": b64(self.weld, np.int32),
            "fields": fields,
            "meta": meta,
        }

    def to_json(self):
        return json.dumps(self.to_dict())


class FacetMesh:
    """A set of facets of a mesh as a mesh of one dimension lower, embedded in
    the space of the parent mesh (``Mesh.boundary_tags``)."""

    def __init__(self, mesh, facets):
        self.parent = mesh
        self.facet_indices = np.asarray(facets, dtype=np.int64)
        f2t = mesh.f2t[0, self.facet_indices]
        lf = np.argmax(mesh.t2f[:, f2t] == self.facet_indices[None, :], axis=0)
        local = np.array(_REF[mesh._kind]["facets"])
        # vertices in the order of the local facet (cyclic for quadrilaterals)
        self.t = mesh.t[local[lf].T, f2t[None, :]] if len(f2t) else np.zeros((local.shape[1], 0), np.int64)
        self.p = mesh.p
        self.cell_type = {"tri": "line", "quad": "line", "tet": "tri", "hex": "quad"}[mesh._kind]
        self.nelements = len(self.facet_indices)
        self.nvertices = self.p.shape[1]

    def dim(self):
        return self.parent.dim() - 1

    def __repr__(self):
        return f"<FacetMesh with {self.nelements} facets of {self.parent!r}>"


class _Field:
    """Values and gradients of a field at the sample points, in scikit-fem's
    ``DiscreteField`` layout (``value``: ``(..., nel, nloc)``, ``grad``:
    ``(..., dim, nel, nloc)``), for callables ``lambda w: w.grad[0]``."""

    def __init__(self, value, grad):
        self.value = value
        self.grad = grad

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.value, dtype=dtype)

    def __getitem__(self, i):
        return self.value[i]

    def _op(self, other, f):
        o = other.value if isinstance(other, _Field) else other
        return f(self.value, o)

    def __add__(self, o):
        return self._op(o, np.add)

    __radd__ = __add__

    def __sub__(self, o):
        return self._op(o, np.subtract)

    def __mul__(self, o):
        return self._op(o, np.multiply)

    __rmul__ = __mul__

    def __pow__(self, o):
        return self._op(o, np.power)


def _is_basis(obj):
    from ..basis import AbstractBasis
    return isinstance(obj, AbstractBasis)


def _normalize_fields(obj, x):
    """[(name, basis | 'vertex' | 'element', array, func)]"""
    from ..element import ElementComposite
    default_basis = obj if _is_basis(obj) else None
    if x is None:
        return []
    if not isinstance(x, dict):
        x = {"u": x}
    out = []
    for name, spec in x.items():
        basis, arr, func = default_basis, None, None
        if isinstance(spec, tuple):
            for item in spec:
                if _is_basis(item):
                    basis = item
                elif callable(item):
                    func = item
                else:
                    arr = np.asarray(item)
        elif callable(spec):
            func = spec
        else:
            arr = np.asarray(spec)
        if basis is None and arr is not None:
            mesh = obj
            if isinstance(mesh, FacetMesh):
                if arr.shape[-1] != mesh.nelements:
                    raise ValueError(f"Array '{name}' must have one value per facet.")
                out.append((name, "element", arr, func))
                continue
            if arr.shape[-1] == mesh.nvertices:
                kind = "vertex"
            elif arr.shape[-1] == mesh.nelements:
                kind = "element"
            else:
                raise ValueError(f"Array '{name}' of length {arr.shape[-1]} matches neither the number of "
                                 "vertices nor elements of the mesh.")
            out.append((name, kind, arr, func))
            continue
        if basis is not None and arr is None and func is not None:
            raise ValueError("A callable needs an array to act on; use a tuple (array, callable).")
        if _is_basis(basis) and isinstance(basis.elem, ElementComposite):
            if func is not None:
                raise ValueError("Callables are not supported for composite bases; split the solution.")
            for i, (a, b) in enumerate(basis.split(arr)):
                out.append((f"{name}{i}", b, a, None))
            continue
        if arr is not None and _is_basis(basis) and arr.shape[0] != basis.N:
            raise ValueError(f"Array '{name}' has length {arr.shape[0]} but basis has {basis.N} DOFs.")
        out.append((name, basis, arr, func))
    return out


def _mesh_of(obj):
    if _is_basis(obj):
        return obj.mesh
    return obj


def sample(obj, x=None, nrefs=None, elements=None, **kwargs):
    """Sample a mesh and finite element fields for visualization.

    Parameters
    ----------
    obj
        A skfemx mesh or ``CellBasis`` (composite bases are split into one
        field per component, named ``u0``, ``u1``, ...).
    x
        The field(s): an array of DOFs of the basis ``obj``; for a mesh an
        array of vertex values (length ``nvertices``) or of elementwise
        constants (length ``nelements``); or a dict from field names to any
        of these or to tuples ``(basis, array)``, ``(array, func)`` or
        ``(basis, array, func)`` where ``func`` acts on the interpolated
        field, e.g. ``lambda w: w.grad[0]``.
    nrefs
        Number of subdivisions of the reference element; by default chosen
        from the polynomial degree, as in scikit-fem.
    elements
        Optional subset of elements: indices, a mask, a subdomain name or a
        predicate of the element midpoints.
    """
    from ..basis import CellBasis
    if isinstance(obj, FacetMesh):
        return _sample_facets(obj, x)
    mesh = _mesh_of(obj)
    from ..mesh import Mesh
    if not isinstance(mesh, Mesh):
        raise TypeError(f"Cannot sample object of type {type(obj)}.")
    if _is_basis(obj) and obj._is_facet:
        raise NotImplementedError("plot a CellBasis; FacetBasis is not supported")
    kind = mesh._kind
    tind = np.arange(mesh.nelements) if elements is None else np.asarray(mesh.normalize_elements(elements),
                                                                          dtype=np.int64)
    fields = _normalize_fields(obj, x)
    from .. import element as _el
    # the points go through the mesh's geometry (quadratic for Mesh*2), the
    # vertex fields through the linear element
    linear = getattr(_el, _LINEAR_ELEMS[kind])()
    if nrefs is None:
        deg = _degree(mesh.elem().maxdeg, kind)
        for (_, b, _, _) in fields:
            if _is_basis(b):
                deg = max(deg, _degree(b.elem.maxdeg, kind))
        nrefs = _default_nrefs(deg)
        if getattr(mesh, "_quadratic", False):
            # curved cells: more subdivisions for visibly smooth edges (up to
            # 3 levels), as long as the plot stays below ~50k sub-cells
            per = 2 ** _DIM[kind]
            budget = int(np.floor(np.log(max(50000 / max(len(tind), 1), 1.0)) / np.log(per)))
            nrefs = max(nrefs, min(3, budget))
    R = _subdivision(kind, int(nrefs))
    X = np.ascontiguousarray(R.p)
    nloc, nsub, nel = X.shape[1], R.t.shape[1], len(tind)
    tl = [int(i) for i in tind]
    lb = CellBasis(mesh, linear)
    P, _, _ = lb._core.sample(None, X, tl)
    C = (R.t.T[None, :, :] + nloc * np.arange(nel)[:, None, None]).reshape(-1, R.t.shape[0])
    Es = _subdivision_edges(kind, R)
    E = (Es.T[None, :, :] + nloc * np.arange(nel)[:, None, None]).reshape(-1, 2)

    point_data, field_shapes, elem_names = {}, {}, {}
    for (name, b, arr, func) in fields:
        if isinstance(b, str) and b == "vertex":
            a = np.asarray(arr, dtype=np.float64)
            rows = a.reshape(-1, a.shape[-1])
            vals = [lb._core.sample(np.ascontiguousarray(r), X, tl)[1][0] for r in rows]
            val = np.stack(vals).reshape(a.shape[:-1] + (nel, nloc))
            elem_names[name] = _LINEAR_ELEMS[kind]
        elif isinstance(b, str) and b == "element":
            a = np.asarray(arr)
            val = np.repeat(a[..., tind][..., None], nloc, axis=-1)
            elem_names[name] = "elementwise constant"
        else:
            core = b._core
            _, v, g = core.sample(np.ascontiguousarray(arr, dtype=np.float64), X, tl, grads=func is not None)
            # ElementVector and the vector-valued (H(div), H(curl)) elements
            vec = b.elem.spec.startswith("vector(") or getattr(b.elem, "provides", ()) != ()
            gdim = mesh.gdim()
            if vec:
                vdim = b.elem.vdim
                value = v.reshape(vdim, nel, nloc)
                grad = None if g is None else g.reshape(vdim, gdim, nel, nloc)
            else:
                value = v.reshape(nel, nloc)
                grad = None if g is None else g.reshape(gdim, nel, nloc)
            val = np.asarray(func(_Field(value, grad))) if func is not None else value
            elem_names[name] = type(b.elem).__name__
        if val.shape[-2:] != (nel, nloc):
            raise ValueError(f"Field '{name}' has unexpected shape {val.shape}.")
        shape = val.shape[:-2]
        val = val.reshape(-1, nel * nloc).T
        if np.iscomplexobj(val):
            logger.warning(f"Field '{name}' is complex; only the real part is visualized.")
            val = val.real
        if len(shape) == 0:
            val = val[:, 0]
        point_data[name] = np.ascontiguousarray(val, dtype=np.float64)
        field_shapes[name] = tuple(int(s) for s in shape)

    meta = {
        "mesh": type(mesh).__name__,
        "nvertices": int(mesh.nvertices),
        "nelements": int(mesh.nelements),
        "nrefs": int(nrefs),
        "elements": elem_names,
    }
    return VisData(points=P, cells=C.astype(np.int64), cell_type=kind, edges=E.astype(np.int64),
                   element=np.repeat(tind, nsub), weld=_weld(P), nloc=nloc, nsub=nsub, refpoints=R.p,
                   point_data=point_data, field_shapes=field_shapes, meta=meta)


def _sample_facets(fm, x):
    """Elementwise constant fields on a FacetMesh (nrefs = 0)."""
    R = _refdom(fm.cell_type)
    nloc, nsub, nel = R.p.shape[1], 1, fm.nelements
    P = np.ascontiguousarray(fm.p[:, fm.t].transpose(1, 2, 0).reshape(-1, fm.p.shape[0]))
    C = (R.t.T[None, :, :] + nloc * np.arange(nel)[:, None, None]).reshape(-1, R.t.shape[0])
    Es = _subdivision_edges(fm.cell_type, R)
    E = (Es.T[None, :, :] + nloc * np.arange(nel)[:, None, None]).reshape(-1, 2)
    point_data, field_shapes, names = {}, {}, {}
    p0 = {"line": "ElementLineP0", "tri": "ElementTriP0", "quad": "ElementQuad0"}[fm.cell_type]
    for (name, _, arr, _) in _normalize_fields(fm, x):
        point_data[name] = np.repeat(np.asarray(arr, dtype=np.float64), nloc)
        field_shapes[name] = ()
        names[name] = p0
    meta = {"mesh": _MESH_NAMES[fm.cell_type], "nvertices": int(fm.nvertices), "nelements": int(nel),
            "nrefs": 0, "elements": names}
    return VisData(points=P, cells=C.astype(np.int64), cell_type=fm.cell_type, edges=E.astype(np.int64),
                   element=np.arange(nel), weld=_weld(P), nloc=nloc, nsub=nsub, refpoints=R.p,
                   point_data=point_data, field_shapes=field_shapes, meta=meta)


__all__ = ["VisData", "sample", "FacetMesh"]
