"""Assembly cases whose results must stay bitwise identical between releases.

``tests/data/main_hashes.json`` holds the SHA-256 of every result as
computed by skfemx before line, quadratic and manifold meshes were added
(``python tests/bitwise_cases.py --write`` regenerates it); the
constant-coefficient forms on simplices (elasticity, Stokes) were recorded
again when they moved to the reference-tensor path of affine cells, and the
cases with explicit zeros when the assembled pattern became structural
(the full element blocks, also without ``cache=True``). The forms use
polynomial coefficients only, so the hashes do not depend on the platform's
libm, and ``test_bitwise.py`` checks them on every build, CPython and Pyodide.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import skfemx as F
from skfemx.helpers import dot, ddot, div, grad, sym_grad

HASHES = Path(__file__).parent / "data" / "main_hashes.json"


def _h(*arrays):
    s = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        s.update(str(a.dtype.str).encode())
        s.update(a.tobytes())
    return s.hexdigest()


def _mat(M):
    M = M.evaluate() if hasattr(M, "evaluate") else M
    d, i, p = M.csr()
    return _h(np.asarray(d), np.asarray(i, np.int64), np.asarray(p, np.int64))


def meshes():
    x = np.linspace(0.0, 1.0, 5) ** 1.3
    yield "tri", F.MeshTri.init_tensor(x, x + 0.1 * x ** 2).refined(1), F.ElementTriP1, F.ElementTriP2
    yield "quad", F.MeshQuad.init_tensor(x, 2.0 * x).refined(1), F.ElementQuad1, F.ElementQuad2
    yield "tet", F.MeshTet.init_tensor(x, x, 0.5 * x), F.ElementTetP1, F.ElementTetP2
    yield "hex", F.MeshHex.init_tensor(x[:4], x[:4], x[:4]), F.ElementHex1, F.ElementHex2


def cases():
    lap = F.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + (1.0 + w.x[0] * w.x[1]) * u * v)
    rob = F.BilinearForm(lambda u, v, w: (1.0 + w.n[0] ** 2 + w.x[1]) * u * v)
    ela = F.BilinearForm(lambda u, v, w: 2.0 * ddot(sym_grad(u), sym_grad(v)) + 3.0 * div(u) * div(v))
    rhs = F.LinearForm(lambda v, w: (1.0 + w.x[0] ** 2) * v)
    vrhs = F.LinearForm(lambda v, w: dot(w.x, v) + w.n[0] * v[0])
    fld = F.BilinearForm(lambda u, v, w: (1.0 + w.k ** 2) * dot(grad(u), grad(v)) + dot(grad(w.k), grad(u)) * v)
    fun = F.Functional(lambda w: w.k ** 2 + w.x[0] * dot(grad(w.k), grad(w.k)))
    stokes = F.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(u) * q - div(v) * p)
    out = {}
    for name, m, E1, E2 in meshes():
        for deg, E in ((1, E1), (2, E2)):
            key = f"{name}-{deg}"
            b = F.Basis(m, E())
            fb = F.FacetBasis(m, E())
            vb = F.Basis(m, F.ElementVector(E()))
            vfb = F.FacetBasis(m, F.ElementVector(E()))
            out[key + "-lap"] = _mat(lap.assemble(b))
            out[key + "-lap-cache"] = _mat(lap.assemble(b, cache=True))
            out[key + "-rob"] = _mat(rob.assemble(fb))
            out[key + "-ela"] = _mat(ela.assemble(vb))
            out[key + "-rhs"] = _h(np.asarray(rhs.assemble(b)))
            out[key + "-vrhs"] = _h(np.asarray(vrhs.assemble(vfb)))
            k = b.doflocs[0] ** 2 + 0.5 * b.doflocs[1]
            out[key + "-fld"] = _mat(fld.assemble(b, k=b.interpolate(k)))
            out[key + "-fun"] = _h(np.array([float(fun.assemble(b, k=b.interpolate(k)))]))
            out[key + "-ffun"] = _h(np.array([float(fun.assemble(fb, k=fb.interpolate(k)))]))
            out[key + "-doflocs"] = _h(b.doflocs)
            out[key + "-edofs"] = _h(np.asarray(b.element_dofs, np.int64))
            s = b.sample(k, nrefs=2)
            out[key + "-sample"] = _h(np.asarray(s.points), np.asarray(s.point_data["u"]))
        mix = F.Basis(m, F.ElementVector(E2()) * E1())
        out[name + "-stokes"] = _mat(stokes.assemble(mix))
        out[name + "-p"] = _h(m.p, np.asarray(m.t, np.int64), np.asarray(m.facets, np.int64), np.asarray(m.t2f, np.int64))
    return out


if __name__ == "__main__":
    res = cases()
    if "--write" in sys.argv:
        HASHES.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(res)} hashes to {HASHES}")
    else:
        old = json.loads(HASHES.read_text())
        bad = [k for k in old if res.get(k) != old[k]]
        print(f"{len(old) - len(bad)}/{len(old)} identical", bad)
