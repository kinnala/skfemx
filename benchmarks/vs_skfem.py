"""End-to-end timings: scikit-fem (spsolve) vs skfemx, same script for both.

Each case builds the mesh and basis, assembles, condenses and solves, and is
timed as a whole (best of --reps runs). The solutions are compared as sorted
values, because the packages number edge and vector dofs differently.

    python benchmarks/vs_skfem.py            # all cases
    python benchmarks/vs_skfem.py --quick    # small cases only
"""
import argparse
import importlib

import numpy as np

from _common import IN_PYODIDE, best_of, header, ms


def stokes_tri(lib, H, k):
    m = lib.MeshTri().refined(k)
    b = lib.Basis(m, lib.ElementVector(lib.ElementTriP2()) * lib.ElementTriP1(), intorder=4)
    A = lib.BilinearForm(lambda u, p, v, q, w: H.ddot(H.grad(u), H.grad(v)) - H.div(v) * p - H.div(u) * q - 1e-8 * p * q).assemble(b)
    f = lib.LinearForm(lambda v, q, w: np.sin(np.pi * w.x[0]) * v[1]).assemble(b)
    return lib.solve(*lib.condense(A, f, D=b.get_dofs().all(["u^1^1", "u^2^1"])))


def poisson(lib, H, mesh, elem):
    b = lib.Basis(mesh, elem)
    A = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v))).assemble(b)
    f = lib.LinearForm(lambda v, w: 1.0 * v).assemble(b)
    return lib.solve(*lib.condense(A, f, D=b.get_dofs()))


def tet_p1(lib, H, n):
    x = np.linspace(0, 1, n)
    return poisson(lib, H, lib.MeshTet.init_tensor(x, x, x), lib.ElementTetP1())


def tet_p2(lib, H, n):
    x = np.linspace(0, 1, n)
    return poisson(lib, H, lib.MeshTet.init_tensor(x, x, x), lib.ElementTetP2())


def elasticity_hex(lib, H, k):
    b = lib.Basis(lib.MeshHex().refined(k), lib.ElementVector(lib.ElementHex1()))
    A = lib.BilinearForm(lambda u, v, w: 2 * H.ddot(H.sym_grad(u), H.sym_grad(v)) + H.trace(H.sym_grad(u)) * H.trace(H.sym_grad(v))).assemble(b)
    f = lib.LinearForm(lambda v, w: v[2]).assemble(b)
    return lib.solve(*lib.condense(A, f, D=b.get_dofs(lambda x: x[0] == 0)))


CASES = [
    # (label, function, argument, quick)
    ("Stokes P2-P1 tri refined(3)", stokes_tri, 3, True),
    ("Stokes P2-P1 tri refined(4)", stokes_tri, 4, True),
    ("Stokes P2-P1 tri refined(5)", stokes_tri, 5, False),
    ("Poisson P1 tet 22^3 nodes", tet_p1, 22, True),
    ("Poisson P1 tet 36^3 nodes", tet_p1, 36, False),
    ("Poisson P2 tet 9^3 nodes", tet_p2, 9, True),
    ("Poisson P2 tet 17^3 nodes", tet_p2, 17, False),
    ("Elasticity Q1 hex refined(3)", elasticity_hex, 3, True),
    ("Elasticity Q1 hex refined(4)", elasticity_hex, 4, False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", default=IN_PYODIDE, help="small cases only (default in Pyodide)")
    ap.add_argument("--full", action="store_true", help="all cases, also in Pyodide")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    quick = a.quick and not a.full
    header("scikit-fem vs skfemx, end to end (mesh + basis + assembly + condense + solve)")
    libs = {}
    for name in ("skfem", "skfemx"):
        libs[name] = (importlib.import_module(name), importlib.import_module(name + ".helpers"))
    import skfem
    print(f"# scikit-fem {getattr(skfem, '__version__', '?')}")
    print(f"{'case':30s} {'dofs':>8s} | {'scikit-fem':>10s} {'skfemx':>10s} ms | speedup | diff (sorted)")
    for label, fn, arg, is_quick in CASES:
        if quick and not is_quick:
            continue
        t_ref, x_ref = best_of(lambda: fn(*libs["skfem"], arg), a.reps)
        t_new, x_new = best_of(lambda: fn(*libs["skfemx"], arg), a.reps)
        x_new = np.asarray(x_new)
        # dof numbering differs between the packages (edge and vector dofs), so
        # compare the sorted solution values
        diff = np.abs(np.sort(x_new) - np.sort(x_ref)).max() / max(np.abs(x_ref).max(), 1e-300)
        print(f"{label:30s} {len(x_ref):8d} | {ms(t_ref):>10s} {ms(t_new):>10s}    | {t_ref / t_new:6.1f}x | {diff:.1e}", flush=True)


if __name__ == "__main__":
    main()
