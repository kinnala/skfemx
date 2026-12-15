"""Conjugate gradients (Jacobi) vs skfemx's Cholesky, thread scaling.

For every case and thread count (one subprocess each, RAYON_NUM_THREADS) it
reports the CG time and iteration count to rtol = 1e-8, skfemx's Cholesky
one-shot (analysis + factorization + solve) and with a reused analysis
(factorization + solve), and, once, scipy's ``cg`` with scikit-fem's
``build_pc_diag`` as a reference for the iteration count. With ``--memory``
the peak RSS of a CG solve and of a Cholesky solve of the largest case are
measured in fresh processes.

    python benchmarks/iterative.py [--threads 1,4] [--cases 0,2] [--memory] [--json out.json]
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

CASES = [
    "Poisson P1 tet 36^3",
    "Poisson P1 tet r6",
    "Poisson P2 tet 17^3",
    "elasticity Q1 hex r4",
    "Poisson P1 tri r8",
]
RTOL = 1e-8


def build(case):
    import numpy as np
    import skfemx as fx
    from skfemx.helpers import ddot, dot, grad, sym_grad, trace
    laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
    if case == 0:
        x = np.linspace(0, 1, 36)
        b, form = fx.Basis(fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP1()), laplace
    elif case == 1:
        b, form = fx.Basis(fx.MeshTet().refined(6), fx.ElementTetP1()), laplace
    elif case == 2:
        x = np.linspace(0, 1, 17)
        b, form = fx.Basis(fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP2()), laplace
    elif case == 3:
        b = fx.Basis(fx.MeshHex().refined(4), fx.ElementVector(fx.ElementHex1()))
        form = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))
    else:
        b, form = fx.Basis(fx.MeshTri().refined(8), fx.ElementTriP1()), laplace
    AII, bI, _, _ = fx.condense(form.assemble(b), np.ones(b.N), D=b.get_dofs())
    return AII.evaluate(), np.ascontiguousarray(np.asarray(bI))


def rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return r / 1024.0 if sys.platform == "darwin" else r


def worker(case, reps, mode):
    import numpy as np
    M, b = build(case)
    out = {"n": M.shape[0], "nnz": M.nnz}
    if mode == "cg-memory":
        r0 = rss()
        M.krylov("cg", b, None, RTOL, pc="diag")
        out.update(rss_before=r0, rss_after=rss())
    elif mode == "cholesky-memory":
        r0 = rss()
        M.solve(b, "cholesky")
        out.update(rss_before=r0, rss_after=rss())
    else:
        best = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            x, its, res, ok = M.krylov("cg", b, None, RTOL, pc="diag")
            best = min(best, time.perf_counter() - t)
        out.update(cg=best, iterations=its, converged=ok)
        r = M.bench_cholesky(list(b), None, max(1, reps))
        out.update(chol_oneshot=r[4] + r[5] + r[6], chol_reused=r[5] + r[6])
        if mode == "with-scipy":
            try:
                import scipy.sparse.linalg as spla
                from skfem.utils import build_pc_diag
                from skfemx.lazy import as_lazy_matrix
                S = as_lazy_matrix(M).to_scipy()
                n = [0]
                t = time.perf_counter()
                spla.cg(S, b, rtol=RTOL, atol=0.0, maxiter=10 * S.shape[0], M=build_pc_diag(S),
                        callback=lambda xk: n.__setitem__(0, n[0] + 1))
                out.update(scipy_cg=time.perf_counter() - t, scipy_iterations=n[0])
            except ImportError:
                pass
    print("RESULT " + json.dumps(out), flush=True)


def run(case, nt, reps, mode):
    env = dict(os.environ, RAYON_NUM_THREADS=str(nt))
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", f"{case},{mode}", "--reps", str(reps)],
                       env=env, capture_output=True, text=True)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    if p.returncode or not line:
        return {"error": p.stderr[-1500:]}
    return json.loads(line[0][7:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cases")
    ap.add_argument("--threads", help="comma-separated thread counts (default 1, 2, 4, ... cpu_count)")
    ap.add_argument("--memory", action="store_true", help="peak RSS of CG and Cholesky for the largest case")
    ap.add_argument("--json")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        c, mode = a.worker.split(",")
        return worker(int(c), a.reps, mode)
    ncpu = os.cpu_count() or 1
    if a.threads:
        threads = [int(s) for s in a.threads.split(",")]
    else:
        threads = sorted({1, ncpu} | {t for t in (2, 4, 8, 16) if t < ncpu})
    cases = [int(s) for s in a.cases.split(",")] if a.cases else list(range(len(CASES)))
    import platform
    print(f"# conjugate gradients (Jacobi), rtol={RTOL:g} (ms) | {platform.system()} {platform.machine()} | {ncpu} logical CPUs")
    results = []
    for c in cases:
        print(f"\n## {CASES[c]}")
        print(f"{'threads':>7s} {'CG':>9s} {'its':>6s} {'Chol 1st':>9s} {'Chol rep':>9s}")
        ref = None
        for nt in threads:
            r = run(c, nt, a.reps, "with-scipy" if nt == threads[0] else "time")
            results.append(dict(case=CASES[c], threads=nt, **r))
            if "error" in r:
                print(f"{nt:7d} failed: {r['error']}")
                continue
            ref = ref or r
            print(f"{nt:7d} {1e3 * r['cg']:9.1f} {r['iterations']:6d} {1e3 * r['chol_oneshot']:9.1f} {1e3 * r['chol_reused']:9.1f}", flush=True)
        if ref and "scipy_cg" in ref:
            print(f"# n = {ref['n']}, nnz = {ref['nnz']}; scipy cg + build_pc_diag: "
                  f"{ref['scipy_iterations']} iterations, {1e3 * ref['scipy_cg']:.1f} ms")
        elif ref:
            print(f"# n = {ref['n']}, nnz = {ref['nnz']}")
    if a.memory:
        big = 1
        print(f"\n## peak RSS, {CASES[big]}, default threads (MiB)")
        for mode in ("cg-memory", "cholesky-memory"):
            r = run(big, ncpu, 1, mode)
            results.append(dict(case=CASES[big], threads=ncpu, mode=mode, **r))
            if "error" not in r:
                print(f"{mode.split('-')[0]:>9s}: {r['rss_after']:.0f} (system built: {r['rss_before']:.0f}, "
                      f"solve adds {r['rss_after'] - r['rss_before']:.0f})")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(cpu_count=ncpu, results=results), f, indent=1)


if __name__ == "__main__":
    main()
