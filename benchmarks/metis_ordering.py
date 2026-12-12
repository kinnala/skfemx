"""Fill-reducing orderings for skfemx's supernodal Cholesky on 3D problems.

Compares, on the same condensed SPD matrix:
  auto        skfemx's default choice (BFS nested dissection, METIS when it pays off)
  ND          skfemx's own BFS nested dissection         (SKFEMX_ORDERING=nd)
  METIS       METIS built into skfemx                    (SKFEMX_ORDERING=metis)
  AMD         faer's AMD                                 (SKFEMX_ORDERING=amd, small cases)
  pymetis     METIS NodeND through pymetis, if installed (external reference)

"analyze" = ordering + symbolic analysis; "factor" = numeric Cholesky (best of
--reps); a cached analysis makes every later solve cost factor + solve only.

    python benchmarks/metis_ordering.py [--quick] [--reps N] [--json out.json] [case numbers...]
"""
import argparse
import json
import os
import time

import numpy as np

import skfemx as fx
from skfemx.helpers import ddot, dot, grad, sym_grad, trace

from _common import IN_PYODIDE, header


def laplace(u, v, w):
    return dot(grad(u), grad(v))


def elasticity(u, v, w):
    e, f = sym_grad(u), sym_grad(v)
    return 2 * ddot(e, f) + trace(e) * trace(f)


def lin(n, a=1.0):
    return np.linspace(0, a, n)


# (label, mesh, element, form, quick)
CASES = [
    ("Tet P1 Laplace", lambda: fx.MeshTet().refined(5), fx.ElementTetP1, laplace, True),
    ("Tet P1 Laplace", lambda: fx.MeshTet().refined(6), fx.ElementTetP1, laplace, False),
    ("Tet P2 Laplace", lambda: fx.MeshTet().refined(4), fx.ElementTetP2, laplace, True),
    ("Tet P2 Laplace", lambda: fx.MeshTet().refined(5), fx.ElementTetP2, laplace, False),
    ("Hex Q1 elasticity", lambda: fx.MeshHex().refined(4), lambda: fx.ElementVector(fx.ElementHex1()), elasticity, True),
    ("Hex Q1 elasticity", lambda: fx.MeshHex.init_tensor(lin(33), lin(33), lin(33)), lambda: fx.ElementVector(fx.ElementHex1()), elasticity, False),
    ("Tet P2 elasticity", lambda: fx.MeshTet().refined(4), lambda: fx.ElementVector(fx.ElementTetP2()), elasticity, True),
    ("Hex Q2 Laplace", lambda: fx.MeshHex().refined(4), fx.ElementHex2, laplace, True),
    ("Tet P1 beam 8:1:1", lambda: fx.MeshTet.init_tensor(lin(161, 8.0), lin(21), lin(21)), fx.ElementTetP1, laplace, True),
]


def pattern_graph(As):
    """Structural graph of A for METIS: explicit zeros kept (structured tet meshes
    have exact-zero P1 couplings that are still in the factor's pattern)."""
    import scipy.sparse as sp
    G = As.tocsr().copy()
    G.data[:] = 1.0
    G = (G + G.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    G.sort_indices()
    return G


def pymetis_order(As):
    import pymetis
    G = pattern_graph(As)
    t = time.perf_counter()
    try:
        perm, _ = pymetis.nested_dissection(adjacency=pymetis.CSRAdjacency(G.indptr, G.indices))
    except (AttributeError, TypeError):
        perm, _ = pymetis.nested_dissection(xadj=G.indptr, adjncy=G.indices)
    return [int(i) for i in perm], time.perf_counter() - t


def run_case(label, mk_mesh, mk_elem, form, reps, with_amd):
    basis = fx.Basis(mk_mesh(), mk_elem())
    A = fx.BilinearForm(form).assemble(basis)
    AII, _, _, _ = fx.condense(A, np.zeros(basis.N), D=basis.get_dofs())
    M = AII.evaluate()
    n = M.shape[0]
    b = [1.0] * n
    rows = []

    def rec(method, env=None, order=None, t_order=None):
        old = os.environ.pop("SKFEMX_ORDERING", None)
        if env:
            os.environ["SKFEMX_ORDERING"] = env
        try:
            picked, nnzl, flops, _, ta, tf, ts, res = M.bench_cholesky(b, order, reps)
        finally:
            os.environ.pop("SKFEMX_ORDERING", None)
            if old is not None:
                os.environ["SKFEMX_ORDERING"] = old
        if t_order is not None:
            ta += t_order
        rows.append(dict(case=label, n=n, method=method, picked=picked, nnzL=nnzl, flops=flops,
                         analyze=ta, factor=tf, solve=ts, residual=res))
        r = rows[-1]
        print(f"{label:18s} {n:7d} {method:8s} [{picked:5s}] {nnzl / 1e6:7.2f}M {flops / 1e9:8.2f}G "
              f"{ta * 1e3:8.0f} {tf * 1e3:9.0f} {ts * 1e3:7.0f} {(ta + tf + ts) * 1e3:9.0f}  {res:.0e}", flush=True)

    rec("auto")
    rec("ND", env="nd")
    rec("METIS", env="metis")
    if with_amd and n <= 60000:
        rec("AMD", env="amd")
    if not IN_PYODIDE:
        try:
            order, t = pymetis_order(AII.to_scipy("csc"))
            rec("pymetis", order=order, t_order=t)
        except ImportError:
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", type=int, help="case numbers (default: all)")
    ap.add_argument("--quick", action="store_true", default=IN_PYODIDE, help="skip the ~200k-dof cases (default in Pyodide)")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-amd", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--json", help="write all rows to this file")
    a = ap.parse_args()
    header("orderings for skfemx Cholesky, 3D")
    print(f"{'case':18s} {'dofs':>7s} {'method':8s} {'used':7s} {'nnz(L)':>8s} {'flops':>9s} "
          f"{'analyze':>8s} {'factor':>9s} {'solve':>7s} {'one-shot':>9s}  residual   (times in ms)")
    rows = []
    for i, (label, mk_mesh, mk_elem, form, quick) in enumerate(CASES):
        if a.cases and i not in a.cases:
            continue
        if not a.cases and a.quick and not a.full and not quick:
            continue
        rows += run_case(label, mk_mesh, mk_elem, form, a.reps, not a.no_amd)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
