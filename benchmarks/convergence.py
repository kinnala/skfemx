"""L2 convergence of the high-order elements on a smooth Poisson problem,
-Laplace u = f on the unit cell with u = prod sin(pi x_i) exp(x_i), u = 0 on
the boundary: the errors and the rates between successive meshes, and the
time, for ElementLinePp, ElementTriP, ElementQuadP, ElementTetP and
ElementHexP of degree 1..8.

    python benchmarks/convergence.py [--cells line,tri,quad,tet,hex] [--pmax 8]
"""
import argparse
import time

import numpy as np

import skfemx as fx
from skfemx.helpers import dot, grad


def error(m, e, intorder=None):
    b = fx.Basis(m, e, intorder=intorder)
    d = m.dim()

    def g(t):
        return np.sin(np.pi * t) * np.exp(t)

    def g2(t):
        return ((1.0 - np.pi ** 2) * np.sin(np.pi * t) + 2.0 * np.pi * np.cos(np.pi * t)) * np.exp(t)

    def u(x):
        r = 1.0
        for i in range(d):
            r = r * g(x[i])
        return r

    def lap(x):
        tot = 0.0
        for i in range(d):
            r = g2(x[i])
            for j in range(d):
                if j != i:
                    r = r * g(x[j])
            tot = tot + r
        return tot

    A = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
    f = fx.LinearForm(lambda v, w: -lap(w.x) * v).assemble(b)
    x = fx.solve(*fx.condense(A, f, D=b.get_dofs()))
    return np.sqrt(float(fx.Functional(lambda w: (w.uh - u(w.x)) ** 2).assemble(b, uh=b.interpolate(x)))), b.N


# (mesh, element, refinement levels per degree)
SETUP = {
    "line": (lambda: fx.MeshLine(np.linspace(0.0, 1.0, 3)), fx.ElementLinePp, lambda p: (1, 2, 3) if p < 7 else (0, 1, 2)),
    "tri": (fx.MeshTri, fx.ElementTriP, lambda p: (1, 2, 3)),
    "quad": (fx.MeshQuad, fx.ElementQuadP, lambda p: (1, 2, 3)),
    "tet": (fx.MeshTet, fx.ElementTetP, lambda p: (1, 2, 3) if p < 6 else (1, 2)),
    "hex": (fx.MeshHex, fx.ElementHexP, lambda p: (1, 2, 3) if p < 4 else (1, 2)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="line,tri,quad,tet,hex")
    ap.add_argument("--pmax", type=int, default=8)
    args = ap.parse_args()
    print(f"{'cell':5s} {'p':>2s} {'N (finest)':>11s} {'L2 errors':>40s} {'rates':>14s} {'time':>8s}")
    for cell in args.cells.split(","):
        M, E, levels = SETUP[cell]
        for p in range(1, args.pmax + 1):
            t = time.perf_counter()
            # ElementHexP's default order 2 * 3p is more than a Laplacian needs
            io = 2 * p + 2 if cell == "hex" else None
            res = [error(M().refined(n) if n else M(), E(p), io) for n in levels(p)]
            errs = [r[0] for r in res]
            rates = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
            print(f"{cell:5s} {p:2d} {res[-1][1]:11d} {' '.join(f'{e:.2e}' for e in errs):>40s} "
                  f"{' '.join(f'{r:.2f}' for r in rates):>14s} {time.perf_counter() - t:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
