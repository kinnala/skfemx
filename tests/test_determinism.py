"""Results must be bitwise identical for any number of threads.

The same assemblies and solves run in subprocesses with RAYON_NUM_THREADS=1
and with several threads; the SHA-256 of every matrix (CSR arrays), vector,
matrix-vector product and solution (direct and conjugate gradients) and the
CG iteration counts must agree.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from skfemx import _core

SCRIPT = r'''
import hashlib, json, sys
import numpy as np
import skfemx as fx
from skfemx import _core
from skfemx.helpers import curl, ddot, div, dot, grad, sym_grad, trace

def h(*arrays):
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()

def mat(M):
    d, i, p = M.csr()
    return h(d, i, p)

out = {}
laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
elast = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))
stokes = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q)
# the same form through the per-point path (a coefficient that is one but
# not a constant of the form compiler)
stokes_pointwise = fx.BilinearForm(lambda u, p, v, q, w: np.sign(w.x[0] + 2.0) * (ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q))
load = fx.LinearForm(lambda v, w: np.sin(w.x[0]) * v)

x = np.linspace(0, 1, 18)
cases = [
    ("tet P2 Poisson", fx.Basis(fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP2()), laplace, "cholesky"),
    ("hex Q1 elasticity", fx.Basis(fx.MeshHex().refined(4), fx.ElementVector(fx.ElementHex1())), elast, "cholesky"),
    ("tri P1 Poisson", fx.Basis(fx.MeshTri().refined(6), fx.ElementTriP1()), laplace, "auto"),
    # quadratic (isoparametric) and embedded (manifold) geometry
    ("tet2 ball P2", fx.Basis(fx.MeshTet2.init_ball(3), fx.ElementTetP2()), laplace, "cholesky"),
    ("sphere P2", fx.Basis(fx.MeshTri2.init_sphere(5), fx.ElementTriP2()), fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v), "cholesky"),
    # skfemx.models: handwritten kernels
    ("models P1 tet", fx.Basis(fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP1()), __import__("skfemx.models", fromlist=["x"]).laplace, "cholesky"),
    ("line P2", fx.Basis(fx.MeshLine1(np.linspace(0, 1, 8001)), fx.ElementLineP2()), laplace, "auto"),
]
for name, b, form, method in cases:
    for cache in (False, True):
        A = form.assemble(b, cache=cache).evaluate()
        out[f"{name} matrix cache={cache}"] = mat(A)
    out[f"{name} matvec"] = h(A.matvec(np.cos(np.arange(A.shape[1]))))
    f = load.assemble(b) if b.elem.__class__.__name__ != "ElementVector" else np.ones(b.N)
    out[f"{name} vector"] = h(np.asarray(f))
    x = fx.solve(*fx.condense(form.assemble(b), np.asarray(f), D=b.get_dofs()), solver=method)
    out[f"{name} solution"] = h(np.asarray(x))
    out[f"{name} topology"] = h(b.mesh.facets, b.mesh.t2f, b.mesh.f2t)
    sv = fx.solver_iter_pcg(rtol=1e-10)
    x = fx.solve(*fx.condense(form.assemble(b), np.asarray(f), D=b.get_dofs()), solver=sv)
    out[f"{name} cg solution"] = h(np.asarray(x))
    out[f"{name} cg iterations"] = sv.last_info["iterations"]

b = fx.Basis(fx.MeshTri().refined(5), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1(), intorder=4)
A = stokes.assemble(b)
M = fx.condense(A, np.ones(b.N), D=b.get_dofs().all(["u^1^1", "u^2^1"]))[0].evaluate()
rhs = np.sin(np.arange(M.shape[0]) + 1.0)
_core.clear_symbolic_cache()
out["stokes LU solution"] = h(M.solve(rhs, "lu"))
out["stokes LU delayed pivots"] = M.lu_delayed()
out["stokes per-point matrix"] = mat(stokes_pointwise.assemble(b).evaluate())
# quadrature-point data, expression fields, pointwise evaluation, projection
xg = np.linspace(0, 1, 18)
bq = fx.Basis(fx.MeshTet.init_tensor(xg, xg, xg), fx.ElementVector(fx.ElementTetP2()))
xq = np.sin(np.arange(bq.N) * 0.37)
sig = lambda w: 1.5 * trace(sym_grad(w.u)) * fx.eye(1.0, 3) + 2.0 * sym_grad(w.u)
S = bq.interpolate(sig, u=xq)
out["qdata materialized"] = h(np.asarray(S))
out["qdata dof field grad"] = h(bq.interpolate(xq).grad)
C = np.asarray(S)[0, 0][None, None] * np.ones((3, 3, 1, 1))
out["qdata matrix"] = mat(fx.BilinearForm(lambda u, v, w: ddot(fx.helpers.mul(w.C, sym_grad(u)), sym_grad(v))).assemble(bq, C=C).evaluate())
out["qdata inlined vector"] = h(np.asarray(fx.LinearForm(lambda v, w: ddot(w.s, sym_grad(v))).assemble(bq, s=S)))
out["qdata elemental"] = h(fx.Functional(lambda w: trace(w.s) ** 2).elemental(bq, s=S))
out["qdata geometry"] = h(bq.global_coordinates(), bq.dx, bq.mesh_parameters())
bs = fx.Basis(bq.mesh, fx.ElementTetP2())
out["qdata project"] = h(bs.project(bq.interpolate(lambda w: w.s[0, 1], s=S)))
# interior facets: cross-side assembly (b0 @ b1), fields from the other side, edges
mt = fx.MeshTet.init_tensor(xg, xg, xg)
ib = [fx.InteriorFacetBasis(mt, fx.ElementTetP2(), side=i) for i in (0, 1)]
dg = fx.BilinearForm(lambda u1, u2, v1, v2, w: (u1 - u2) * (v1 - v2) / w.h
                     - 0.5 * dot(grad(u1) + grad(u2), w.n) * (v1 - v2))
out["interior facets b0 @ b1"] = mat(dg.assemble(ib[0] @ ib[1]).evaluate())
xs = np.sin(np.arange(ib[0].N) * 0.41)
jmp = fx.Functional(lambda w: w.h * dot(grad(w.u1) - grad(w.u2), w.n) ** 2)
out["interior facets jump elemental"] = h(jmp.elemental(ib[0], u1=ib[0].interpolate(xs), u2=ib[1].interpolate(xs)))
mp = mt.with_paths({"diag": lambda x: np.isclose(x[0], x[1])})
eb = fx.EdgeBasis(mp, fx.ElementTetP2(), edges="diag")
out["edge basis matrix"] = mat(fx.BilinearForm(lambda u, v, w: dot(grad(u), w.t) * dot(grad(v), w.t) + u * v).assemble(eb).evaluate())
# adaptive refinement with tags carried over
ma = fx.MeshTet.init_tensor(xg, xg, xg).with_defaults().with_paths({"diag": lambda x: np.isclose(x[0], x[1])})
ra = ma.refined(np.arange(0, ma.nelements, 5)).refined(np.arange(0, 400))
out["adaptive tet"] = h(ra.p, ra.t, *ra.boundaries.values(), *ra.paths.values())
# Krylov solvers with ILU on an unsymmetric system, and an eigenproblem
bc = fx.Basis(fx.MeshTri().refined(8), fx.ElementTriP1())
cd = fx.BilinearForm(lambda u, v, w: 1e-2 * dot(grad(u), grad(v)) + grad(u)[0] * v)
Ac, fc = fx.condense(cd.assemble(bc), load.assemble(bc), D=bc.get_dofs(), expand=False)
Ac = Ac.evaluate()
for meth in ("gmres", "bicgstab"):
    sv = fx.solver_iter_krylov(meth, M=fx.build_pc_ilu(Ac), rtol=1e-10)
    out[f"{meth} ilu solution"] = h(np.asarray(fx.solve(Ac, fc, solver=sv)))
    out[f"{meth} ilu iterations"] = sv.last_info["iterations"]
be = fx.Basis(fx.MeshTet.init_tensor(xg, xg, xg), fx.ElementTetP2())
Ke = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(be)
Me = fx.BilinearForm(lambda u, v, w: u * v).assemble(be)
L, Xe = fx.solve(*fx.condense(Ke, Me, D=be.get_dofs()), solver=fx.solver_eigen_sym(k=4, sigma=0.0))
out["eigen"] = h(L, Xe)
# generic elements with oriented entity DOFs (face matrices of ElementTetP)
xt = np.linspace(0, 1, 7)
bh = fx.Basis(fx.MeshTet.init_tensor(xt, xt, xt), fx.ElementTetP(4))
Ah = laplace.assemble(bh).evaluate()
out["TetP(4) matrix"] = mat(Ah)
xh = np.sin(np.arange(bh.N) * 0.37)
out["TetP(4) field functional"] = h(np.asarray([float(fx.Functional(lambda w: w.u ** 2 + dot(grad(w.u), grad(w.u))).assemble(bh, u=bh.interpolate(xh)))]))
out["TetP(4) solution"] = h(np.asarray(fx.solve(*fx.condense(Ah, load.assemble(bh), D=bh.get_dofs()))))
bq3 = fx.Basis(fx.MeshQuad().refined(5), fx.ElementQuadP(5))
out["QuadP(5) matrix"] = mat(laplace.assemble(bq3).evaluate())
# H(div) / H(curl): Piola maps, face moments of higher order, mixed Poisson
bm = fx.Basis(fx.MeshTet.init_tensor(xt, xt, xt), fx.ElementTetRT(2) * fx.ElementDG(fx.ElementTetP(1)))
mp = fx.BilinearForm(lambda s, u, t, v, w: dot(s, t) + u * div(t) + div(s) * v)
Am = mp.assemble(bm).evaluate()
out["TetRT(2) x DG mixed matrix"] = mat(Am)
out["TetRT(2) x DG mixed solution"] = h(np.asarray(fx.solve(Am, fx.LinearForm(lambda t, v, w: np.sin(w.x[0]) * v).assemble(bm))))
bn = fx.Basis(fx.MeshHex().refined(3), fx.ElementHexN(2))
out["HexN(2) curl-curl matrix"] = mat(fx.BilinearForm(lambda u, v, w: dot(curl(u), curl(v)) + dot(u, v)).assemble(bn).evaluate())
print("RESULT " + json.dumps(out))
'''


def run(threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    p = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")][0]
    return json.loads(line[7:])


@pytest.mark.skipif(sys.platform == "emscripten", reason="no subprocesses in Pyodide")
def test_bitwise_identical_for_any_thread_count():
    ref = run(1)
    assert ref["stokes LU delayed pivots"] > 0
    for nt in sorted({2, 3, max(4, os.cpu_count() or 1)}):
        got = run(nt)
        diff = [k for k in ref if ref[k] != got[k]]
        assert not diff, f"{nt} threads differ from 1 thread in: {diff}"
