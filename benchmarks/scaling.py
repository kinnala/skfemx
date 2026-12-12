"""Thread scaling of skfemx's native hot paths, stage by stage.

Every case runs in a fresh subprocess per thread count, with
RAYON_NUM_THREADS set before skfemx is imported. Stages:

  mesh        building the mesh (refinement, ``Mesh.p``)
  topology    facets/edges (forced with ``boundary_facets()``)
  basis       dof numbering
  assembly    ``BilinearForm(...).assemble(basis).evaluate()``
  condense    eliminating the boundary dofs
  analyze     ordering + symbolic analysis
  factor      numeric factorization (Cholesky, or LU for Stokes)
  solve       triangular solves (included in "factor" for LU)

Peak resident memory (RSS) of each run is printed as well.

The solution's SHA-256 is printed per thread count: it must be the same for
every thread count (bitwise determinism).

    python benchmarks/scaling.py [--threads 1,2,4] [--cases 0,3] [--reps N] [--json out.json]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

CASES = [
    "tet P1 Poisson 36^3",
    "tet P2 Poisson 17^3",
    "hex Q1 elasticity r4",
    "tet P1 Poisson r6",
    "Stokes P2-P1 tri r6",
    "tri P1 Poisson r6",
]
STAGES = ["mesh", "topology", "basis", "assembly", "condense", "analyze", "factor", "solve", "total"]


def worker(case, reps):
    import numpy as np
    import skfemx as fx
    from skfemx import _core
    from skfemx.helpers import ddot, div, dot, grad, sym_grad, trace

    laplace = fx.BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
    elast = fx.BilinearForm(lambda u, v, w: 2 * ddot(sym_grad(u), sym_grad(v)) + trace(sym_grad(u)) * trace(sym_grad(v)))
    stokes = fx.BilinearForm(lambda u, p, v, q, w: ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q)

    t = {}
    t0 = time.perf_counter()

    def lap(name):
        nonlocal t0
        t1 = time.perf_counter()
        t[name] = t.get(name, 0.0) + t1 - t0
        t0 = t1

    lu = False
    if case == CASES[0]:
        x = np.linspace(0, 1, 36)
        m, e, form = fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP1(), laplace
    elif case == CASES[1]:
        x = np.linspace(0, 1, 17)
        m, e, form = fx.MeshTet.init_tensor(x, x, x), fx.ElementTetP2(), laplace
    elif case == CASES[2]:
        m, e, form = fx.MeshHex().refined(4), fx.ElementVector(fx.ElementHex1()), elast
    elif case == CASES[3]:
        m, e, form = fx.MeshTet().refined(6), fx.ElementTetP1(), laplace
    elif case == CASES[4]:
        m, e, form, lu = fx.MeshTri().refined(6), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1(), stokes, True
    elif case == CASES[5]:
        m, e, form = fx.MeshTri().refined(6), fx.ElementTriP1(), laplace
    else:
        raise ValueError(case)
    m.p
    lap("mesh")
    m.boundary_facets()
    lap("topology")
    b = fx.Basis(m, e, intorder=4) if lu else fx.Basis(m, e)
    b.N
    lap("basis")
    A = form.assemble(b).evaluate()
    lap("assembly")
    D = b.get_dofs().all(["u^1^1", "u^2^1"]) if lu else b.get_dofs()
    AII, bI, _, _ = fx.condense(A, np.sin(np.arange(b.N) + 1.0), D=D)
    M = AII.evaluate()
    rhs = np.ascontiguousarray(np.asarray(bI), dtype=np.float64)
    lap("condense")
    if lu:
        _core.clear_symbolic_cache()
        x = M.solve(rhs, "lu")
        t_cold = time.perf_counter() - t0
        best = float("inf")
        for _ in range(max(1, reps)):
            s = time.perf_counter()
            x = M.solve(rhs, "lu")
            best = min(best, time.perf_counter() - s)
        t["analyze"] = max(0.0, t_cold - best)
        t["factor"] = best
        t["solve"] = 0.0
    else:
        res = M.bench_cholesky(list(rhs), None, max(1, reps))
        t["analyze"], t["factor"], t["solve"] = res[4], res[5], res[6]
        x = M.solve(rhs, "cholesky")
    t["total"] = sum(t[s] for s in STAGES[:-1])
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # KiB -> MiB (Linux)
        if sys.platform == "darwin":
            rss /= 1024.0                                                      # bytes there
    except ImportError:
        rss = float("nan")
    out = dict(case=case, n=int(M.shape[0]), times=t, sha256=hashlib.sha256(np.asarray(x).tobytes()).hexdigest(),
               parallel=bool(_core.parallel_enabled()), peak_rss_mib=rss)
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", help="comma-separated thread counts (default 1,2,4,8,... up to cpu_count)")
    ap.add_argument("--cases", help="comma-separated case numbers (default all)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--json")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker is not None:
        return worker(CASES[int(a.worker)], a.reps)
    ncpu = os.cpu_count() or 1
    if a.threads:
        threads = [int(s) for s in a.threads.split(",")]
    else:
        threads, k = [], 1
        while k < ncpu:
            threads.append(k)
            k *= 2
        threads.append(ncpu)
    cases = [int(s) for s in a.cases.split(",")] if a.cases else list(range(len(CASES)))
    import platform
    print(f"# skfemx thread scaling | {platform.system()} {platform.machine()} | {ncpu} logical CPUs | "
          f"Python {platform.python_version()}")
    results = []
    for ci in cases:
        print(f"\n## {CASES[ci]}")
        print(f"{'threads':>7s} " + " ".join(f"{s:>9s}" for s in STAGES) + f" {'RSS MiB':>8s}  sha256")
        hashes = set()
        for nt in threads:
            env = dict(os.environ, RAYON_NUM_THREADS=str(nt))
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", str(ci), "--reps", str(a.reps)],
                               env=env, capture_output=True, text=True)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
            if p.returncode or not line:
                print(f"{nt:7d} failed:\n{p.stderr[-2000:]}")
                continue
            r = json.loads(line[0][7:])
            r["threads"] = nt
            results.append(r)
            hashes.add(r["sha256"])
            print(f"{nt:7d} " + " ".join(f"{1e3 * r['times'][s]:9.1f}" for s in STAGES) + f" {r['peak_rss_mib']:8.0f}  {r['sha256'][:12]}",
                  flush=True)
        print(f"# n = {results[-1]['n'] if results else '?'}; solutions "
              + ("bitwise identical for all thread counts" if len(hashes) == 1 else f"DIFFER ({len(hashes)} distinct)"))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(cpu_count=ncpu, platform=platform.platform(), processor=platform.processor(),
                           results=results), f, indent=1)


if __name__ == "__main__":
    main()
