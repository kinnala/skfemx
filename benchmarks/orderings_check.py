"""Fill-reducing orderings of skfemx's Cholesky on a fixed set of matrices.

For each matrix: the ordering picked under the default policy (``auto``), and
nnz(L) and predicted flops with ``SKFEMX_ORDERING=amd`` and ``auto``. Used as
the reference when the AMD implementation changes: the results must not.

    python benchmarks/amd_baseline.py [--json out.json] [--check ref.json] [--timing]

``--check`` compares with an earlier ``--json`` output (same orderings; nnz(L)
and flops within 1 %). ``--timing`` also reports the ordering time of AMD
alone on the large P2 triangle and Q2 hexahedron matrices. NumPy only, so it
runs in Pyodide as well.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import skfemx as fx
from skfemx import _core
from skfemx.helpers import ddot, dot, grad, sym_grad, trace


def poisson(u, v, w):
    return dot(grad(u), grad(v)) + u * v


def elasticity(u, v, w):
    e, f = sym_grad(u), sym_grad(v)
    return 2 * ddot(e, f) + trace(e) * trace(f) + dot(u, v)


def fem(mesh, elem, form):
    b = fx.Basis(mesh, elem)
    return fx.BilinearForm(form).assemble(b).evaluate()


def stokes_pattern():
    """Taylor-Hood P2-P1 on triangles: the pattern of A + A^T with SPD values."""
    b = fx.Basis(fx.MeshTri().refined(4), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1(), intorder=4)
    from skfemx.helpers import div
    A = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q).assemble(b).evaluate()
    return spd_from_pattern(*csc_pattern(A))


def csc_pattern(M):
    _, ri, cp = M.csc()
    n = M.shape[0]
    cols = np.repeat(np.arange(n), np.diff(cp))
    return n, np.asarray(ri), cols


def spd_from_pattern(n, rows, cols):
    """A symmetric, diagonally dominant matrix with the pattern of the edges."""
    off = rows != cols
    r, c = np.concatenate([rows[off], cols[off]]), np.concatenate([cols[off], rows[off]])
    key = np.unique(r * n + c)
    r, c = key // n, key % n
    deg = np.bincount(r, minlength=n).astype(float)
    rr = np.concatenate([r, np.arange(n)])
    cc = np.concatenate([c, np.arange(n)])
    vv = np.concatenate([-np.ones(len(r)), deg + 1.0])
    return _core.SparseMatrix.from_triplets(n, n, rr.tolist(), cc.tolist(), vv.tolist())


def graph(n, edges):
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return spd_from_pattern(n, e[:, 0], e[:, 1])


def grid2(k):
    idx = np.arange(k * k).reshape(k, k)
    return k * k, np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                                  np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)])


def grid3(k):
    idx = np.arange(k ** 3).reshape(k, k, k)
    return k ** 3, np.concatenate([np.stack([idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()], 1),
                                   np.stack([idx[:, :-1, :].ravel(), idx[:, 1:, :].ravel()], 1),
                                   np.stack([idx[:-1, :, :].ravel(), idx[1:, :, :].ravel()], 1)])


def random_graph(n, deg, seed):
    rng = np.random.default_rng(seed)
    m = n * deg // 2
    e = rng.integers(0, n, size=(m, 2))
    return n, e


def dense_rows(k, ndense):
    n, e = grid2(k)
    extra = [(n + d, v) for d in range(ndense) for v in range(n)]
    return n + ndense, np.concatenate([e, np.asarray(extra)])


def matrices(large=False):
    yield "tri P1 Poisson", lambda: fem(fx.MeshTri().refined(5), fx.ElementTriP1(), poisson)
    yield "tri P2 Poisson", lambda: fem(fx.MeshTri().refined(4), fx.ElementTriP2(), poisson)
    yield "tri P2 Poisson 66k", lambda: fem(fx.MeshTri().refined(7), fx.ElementTriP2(), poisson)
    yield "tet P1 Poisson", lambda: fem(fx.MeshTet().refined(3), fx.ElementTetP1(), poisson)
    yield "tet P2 Poisson", lambda: fem(fx.MeshTet().refined(3), fx.ElementTetP2(), poisson)
    yield "tet P2 Poisson 30k", lambda: fem(fx.MeshTet().refined(4), fx.ElementTetP2(), poisson)
    yield "quad Q1 Poisson", lambda: fem(fx.MeshQuad().refined(5), fx.ElementQuad1(), poisson)
    yield "quad Q2 Poisson", lambda: fem(fx.MeshQuad().refined(4), fx.ElementQuad2(), poisson)
    yield "hex Q1 Poisson", lambda: fem(fx.MeshHex().refined(3), fx.ElementHex1(), poisson)
    yield "hex Q2 Poisson", lambda: fem(fx.MeshHex().refined(3), fx.ElementHex2(), poisson)
    yield "hex Q2 Poisson 36k", lambda: fem(fx.MeshHex().refined(4), fx.ElementHex2(), poisson)
    yield "tri P2 elasticity", lambda: fem(fx.MeshTri().refined(4), fx.ElementVector(fx.ElementTriP2()), elasticity)
    yield "hex Q1 elasticity", lambda: fem(fx.MeshHex().refined(4), fx.ElementVector(fx.ElementHex1()), elasticity)
    yield "tet P2 elasticity", lambda: fem(fx.MeshTet().refined(3), fx.ElementVector(fx.ElementTetP2()), elasticity)
    yield "Stokes P2-P1 pattern", stokes_pattern
    yield "random n=400 d=6", lambda: graph(*random_graph(400, 6, 1))
    yield "random n=3000 d=6", lambda: graph(*random_graph(3000, 6, 2))
    yield "random n=20000 d=8", lambda: graph(*random_graph(20000, 8, 3))
    yield "path 1000", lambda: graph(1000, [(i, i + 1) for i in range(999)])
    yield "star 500", lambda: graph(500, [(0, i) for i in range(1, 500)])
    yield "grid 70x70", lambda: graph(*grid2(70))
    yield "grid 20^3", lambda: graph(*grid3(20))
    yield "grid 60x60 + 3 dense rows", lambda: graph(*dense_rows(60, 3))


def bench(M, mode):
    old = os.environ.get("SKFEMX_ORDERING")
    if mode == "auto":
        os.environ.pop("SKFEMX_ORDERING", None)
    else:
        os.environ["SKFEMX_ORDERING"] = mode
    try:
        n = M.shape[0]
        ordering, nnz_l, flops, nsuper, ta, tf, ts, res = M.bench_cholesky(np.ones(n).tolist(), None, 1)
    finally:
        if old is None:
            os.environ.pop("SKFEMX_ORDERING", None)
        else:
            os.environ["SKFEMX_ORDERING"] = old
    return dict(ordering=ordering, nnz_l=int(nnz_l), flops=float(flops), t_analyze=ta, residual=res)


def run(timing=False):
    out = {}
    for name, mk in matrices():
        M = mk()
        r = dict(n=M.shape[0], nnz=M.nnz, amd=bench(M, "amd"), auto=bench(M, "auto"))
        if hasattr(M, "amd_order"):
            r["amd_perm_sum"] = int(np.dot(np.asarray(M.amd_order(), dtype=np.int64), np.arange(M.shape[0]) % 9973))
        out[name] = r
        print(f"{name:28s} n={r['n']:7d}  auto={r['auto']['ordering']:6s} nnzL={r['auto']['nnz_l']:10d} "
              f"flops={r['auto']['flops']:.3e} | amd nnzL={r['amd']['nnz_l']:10d} flops={r['amd']['flops']:.3e} "
              f"t={1e3 * r['amd']['t_analyze']:7.1f} ms", flush=True)
    return out


def check(out, ref):
    bad = 0
    for name, r in ref.items():
        if name not in out:
            continue
        o = out[name]
        for mode in ("amd", "auto"):
            a, b = o[mode], r[mode]
            d_nnz = a["nnz_l"] / b["nnz_l"] - 1
            d_fl = a["flops"] / b["flops"] - 1
            same = a["ordering"] == b["ordering"]
            ok = same and d_nnz <= 0.01 and d_fl <= 0.01
            if not ok or d_nnz or d_fl:
                print(f"{'OK  ' if ok else 'FAIL'} {name:28s} {mode:4s} ordering {b['ordering']}->{a['ordering']} "
                      f"nnz(L) {100 * d_nnz:+.3f} % flops {100 * d_fl:+.3f} %")
            bad += not ok
    print("all orderings, nnz(L) and flops match" if not bad else f"{bad} mismatch(es)")
    return bad


def timing():
    """AMD alone (SKFEMX_ORDERING=amd analysis minus nothing: the ordering is
    timed through SparseMatrix.amd_order when available)."""
    for name, mk in matrices():
        if not name.endswith(("66k", "36k")):
            continue
        M = mk()
        for impl in ("skfemx", "faer"):
            try:
                M.amd_order(impl)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                continue
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                M.amd_order(impl)
                ts.append(time.perf_counter() - t)
            print(f"AMD {impl:6s} {name:24s} {1e3 * min(ts):8.1f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--check")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    out = run()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    if a.timing:
        timing()
    if a.check:
        with open(a.check) as f:
            sys.exit(1 if check(out, json.load(f)) else 0)
