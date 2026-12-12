"""Sparse direct solvers on assembled FEM matrices:
skfemx's own LU and Cholesky vs faer's vs scipy spsolve.

"one-shot" includes the symbolic analysis (cache cleared before each run);
"repeated" reuses the analysis, as in Newton or time stepping with cache=True.

    python benchmarks/solvers.py [--quick] [--reps N]
"""
import argparse

import numpy as np
import scipy.sparse.linalg as spla

import skfemx as fx
from skfemx import _core
from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace

from _common import IN_PYODIDE, best_of, header, ms

stokes = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q)
laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
elast = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))


def cases(quick):
    th = fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1()
    for k in ((4, 5) if quick else (4, 5, 6)):
        b = fx.Basis(fx.MeshTri().refined(k), th, intorder=4)
        yield f"Stokes P2-P1 tri r{k}", stokes, b, b.get_dofs().all(["u^1^1", "u^2^1"]), False
    b = fx.Basis(fx.MeshTet().refined(2 if quick else 3), fx.ElementVector(fx.ElementTetP2()) * fx.ElementTetP1(), intorder=4)
    yield f"Stokes P2-P1 tet r{2 if quick else 3}", stokes, b, b.get_dofs().all(["u^1^1", "u^2^1", "u^3^1"]), False
    for k in ((6,) if quick else (6, 7)):
        b = fx.Basis(fx.MeshTri().refined(k), fx.ElementTriP2())
        yield f"Poisson P2 tri r{k}", laplace, b, b.get_dofs(), True
    b = fx.Basis(fx.MeshTet().refined(3), fx.ElementTetP2())
    yield "Poisson P2 tet r3", laplace, b, b.get_dofs(), True
    b = fx.Basis(fx.MeshHex().refined(3 if quick else 4), fx.ElementVector(fx.ElementHex1()))
    yield f"Elasticity Q1 hex r{3 if quick else 4}", elast, b, b.get_dofs(), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", default=IN_PYODIDE)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    header("sparse direct solvers (ms): skfemx own vs faer vs scipy spsolve")
    print(f"{'problem':24s} {'N':>7s} | {'LU':>8s} {'faer LU':>8s} {'spsolve':>8s} | {'Chol':>8s} {'faer Ch':>8s} | {'LU rep':>8s} {'Chol rep':>8s}")
    for name, form, b, D, spd in cases(a.quick and not a.full):
        AII, bI, _, _ = fx.condense(form.assemble(b), np.sin(np.arange(b.N)), D=D)
        M = AII.evaluate()
        rhs = np.asarray(bI)
        As = AII.to_scipy("csc")
        reps = a.reps if M.shape[0] < 30000 else max(1, a.reps - 1)

        def one_shot(method):
            def f():
                _core.clear_symbolic_cache()
                return M.solve(rhs, method)
            return f

        t_lu, x = best_of(one_shot("lu"), reps)
        t_flu, _ = best_of(lambda: M.solve(rhs, "faer-lu"), reps)
        t_sp, xs = best_of(lambda: spla.spsolve(As, rhs), reps)
        assert np.abs(x - xs).max() <= 1e-6 * np.abs(xs).max(), name
        M.solve(rhs, "lu")
        t_lur, _ = best_of(lambda: M.solve(rhs, "lu"), reps)
        row = f"{name:24s} {M.shape[0]:7d} | {ms(t_lu)} {ms(t_flu)} {ms(t_sp)} | "
        if spd:
            t_ch, _ = best_of(one_shot("cholesky"), reps)
            t_fch, _ = best_of(lambda: M.solve(rhs, "faer-cholesky"), reps)
            M.solve(rhs, "cholesky")
            t_chr, _ = best_of(lambda: M.solve(rhs, "cholesky"), reps)
            row += f"{ms(t_ch)} {ms(t_fch)} | {ms(t_lur)} {ms(t_chr)}"
        else:
            row += f"{'':8s} {'':8s} | {ms(t_lur)}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
