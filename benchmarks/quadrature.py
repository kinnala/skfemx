"""Quadrature-point data: costs of the different routes.

1. Bilinear assembly with a coefficient given as quadrature data (computed in
   NumPy) against the same coefficient written in the form language.
2. ``basis.interpolate(callable)`` materialization of a stress field against
   NumPy evaluation of the same formula on the materialized gradient.
3. A residual with the stress as an inlined expression Field against the
   same stress passed as materialized quadrature data.
4. ``basis.project`` onto a P2 tet basis, first call and repeated.

scikit-fem equivalents are timed where scikit-fem is installed.

    python benchmarks/quadrature.py [--quick] [--reps N]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _common import best_of, header, ms  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true")
p.add_argument("--full", action="store_true")
p.add_argument("--reps", type=int, default=3)
args = p.parse_args()
n = 7 if args.quick else (17 if args.full else 12)

import skfemx as fx  # noqa: E402
from skfemx.helpers import ddot, dot, eye, grad, sym_grad, trace  # noqa: E402

try:
    import skfem
except ImportError:
    skfem = None

header(f"quadrature-point data, P2 tetrahedra {n}^3")
t = np.linspace(0, 1, n + 1)
m = fx.MeshTet.init_tensor(t, t, t)
b = fx.Basis(m, fx.ElementTetP2())
bv = fx.Basis(m, fx.ElementVector(fx.ElementTetP2()))
print(f"# {b.nelems} elements, {b.nqp} points per element, "
      f"scalar N = {b.N}, vector N = {bv.N}")


def row(name, t_skfemx, t_skfem=None):
    ref = ms(t_skfem) if t_skfem is not None else "       -"
    print(f"{name:<58s} {ms(t_skfemx)} {ref}")


print(f"{'case':<58s} {'skfemx':>8s} {'skfem':>8s}   (ms, best of {args.reps})")

# 1. coefficient as quadrature data vs form language ------------------------
x = b.global_coordinates()
k = 1.0 + x[0] ** 2 * np.sin(x[1])
a_q = fx.BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v)))
a_f = fx.BilinearForm(lambda u, v, w: (1.0 + w.x[0] ** 2 * np.sin(w.x[1])) * dot(grad(u), grad(v)))
for cache in (False, True):
    fx.evaluate(a_q.assemble(b, k=k, cache=cache))
    fx.evaluate(a_f.assemble(b, cache=cache))
    tq = best_of(lambda: fx.evaluate(a_q.assemble(b, k=k, cache=cache)), args.reps)[0]
    tf = best_of(lambda: fx.evaluate(a_f.assemble(b, cache=cache)), args.reps)[0]
    row(f"1. Poisson, coefficient as quadrature data (cache={cache})", tq)
    row(f"1. Poisson, coefficient in the form language (cache={cache})", tf)
if skfem is not None:
    ms_ = skfem.MeshTet(m.p, m.t)
    bs = skfem.Basis(ms_, skfem.ElementTetP2())
    from skfem.helpers import dot as sdot, grad as sgrad
    xs = bs.global_coordinates()
    ks = 1.0 + xs[0] ** 2 * np.sin(xs[1])
    sa = skfem.BilinearForm(lambda u, v, w: w.k * sdot(sgrad(u), sgrad(v)))
    tsk = best_of(lambda: sa.assemble(bs, k=ks), max(1, args.reps // 2))[0]
    print(f"{'   scikit-fem, coefficient as quadrature data':<58s} {'':8s} {ms(tsk)}")

# 2. materialization of an expression Field vs NumPy -------------------------
lmbda, mu = 2.0, 0.5
xv = np.sin(np.arange(bv.N) * 0.37)


def stress(w):
    return lmbda * trace(sym_grad(w.u)) * eye(1.0, 3) + 2 * mu * sym_grad(w.u)


def mat_expr():
    return np.asarray(bv.interpolate(stress, u=xv))


def mat_numpy():
    G = np.asarray(bv.interpolate(xv).grad)
    E = 0.5 * (G + G.transpose(1, 0, 2, 3))
    return lmbda * np.einsum("ii...", E) * np.eye(3)[:, :, None, None] + 2 * mu * E


s1, s2 = mat_expr(), mat_numpy()
assert np.abs(s1 - s2).max() < 1e-12 * np.abs(s2).max()
row("2. stress: interpolate(callable) materialized (Rust tape)", best_of(mat_expr, args.reps)[0])
t_np = best_of(mat_numpy, args.reps)[0]
tsk = None
if skfem is not None:
    bsv = skfem.Basis(ms_, skfem.ElementVector(skfem.ElementTetP2()))
    xsv = np.sin(np.arange(bsv.N) * 0.37)

    def sk_numpy():
        G = bsv.interpolate(xsv).grad
        E = 0.5 * (G + G.transpose(1, 0, 2, 3))
        return lmbda * np.einsum("ii...", E) * np.eye(3)[:, :, None, None] + 2 * mu * E
    tsk = best_of(sk_numpy, max(1, args.reps // 2))[0]
row("2. stress: NumPy on the materialized gradient", t_np, tsk)

# 3. inlined expression Field vs materialized quadrature data ---------------
res = fx.LinearForm(lambda v, w: ddot(w.s, sym_grad(v)))
S = bv.interpolate(stress, u=xv)
Sq = np.asarray(S)
r1 = np.asarray(res.assemble(bv, s=S))
r2 = np.asarray(res.assemble(bv, s=Sq))
assert np.allclose(r1, r2, rtol=1e-12, atol=1e-12 * np.abs(r1).max())
row("3. residual, stress inlined (expression Field)", best_of(lambda: np.asarray(res.assemble(bv, s=S)), args.reps)[0])
row("3. residual, stress as quadrature data (incl. copy)", best_of(lambda: np.asarray(res.assemble(bv, s=Sq)), args.reps)[0])
row("3. residual, materialize + quadrature data",
    best_of(lambda: np.asarray(res.assemble(bv, s=np.asarray(bv.interpolate(stress, u=xv)))), args.reps)[0])

# 4. projection ---------------------------------------------------------------
f = lambda x: np.sin(np.pi * x[0]) * x[1]


def first():
    bp = fx.Basis(m, fx.ElementTetP2())
    bp.global_coordinates()
    return bp.project(f)


bp = fx.Basis(m, fx.ElementTetP2())
bp.project(f)
row("4. project sin(pi x) y onto P2, first call (mass + Cholesky)", best_of(first, max(1, args.reps // 2))[0])
row("4. project, repeated (cached factorization)", best_of(lambda: bp.project(lambda x: x[0] * x[1]), args.reps)[0])
if skfem is not None:
    tsk = best_of(lambda: bs.project(lambda x: x[0] * x[1]), max(1, args.reps // 2))[0]
    print(f"{'   scikit-fem project (each call)':<58s} {'':8s} {ms(tsk)}")
