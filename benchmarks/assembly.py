"""Bilinear-form assembly: skfemx vs scikit-fem (cforms when available).

For every case it reports the time spent in skfemx's Rust core (element loop
plus scatter into CSR, best run, printed under SKFEMX_PROFILE=1; with a
cached pattern this is all of the work) and the total assembly time seen
from Python, one-shot and with ``cache=True`` (cached sparsity pattern and
entry positions), with 1 thread and with all threads. The reference is scikit-fem master's
``skfem.experimental.cforms.CBilinearForm(cache_sparsity=True)`` when
scikit-fem master and a C compiler are present, plain scikit-fem
``BilinearForm`` otherwise (skipped for the expensive cases).

    python benchmarks/assembly.py [--reps N] [--cases 0,1] [--threads 1,4] [--models]

``--models`` assembles the linear elasticity and Poisson cases with
``skfemx.models`` (handwritten kernels on affine simplices) instead of the
same forms written out.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

CASES = [
    "Neo-Hookean tangent, vector P2 tet 13^3",
    "linear elasticity, vector P2 tet 13^3",
    "Poisson P1 tet 36^3",
    "Poisson P2 tet 17^3",
    "Stokes P2-P1 tet 13^3",
]
mu, lmbda = 1.0, 10.0


def setup(lib, case):
    """(form function, basis, kwargs for assemble) for skfemx or skfem."""
    import numpy as np
    if lib == "skfemx":
        import skfemx as F
        import skfemx.helpers as H
    else:
        import skfem as F
        import skfem.helpers as H
    if case in (0, 1, 4):
        x = np.linspace(0, 1, 13)
    elif case == 2:
        x = np.linspace(0, 1, 36)
    else:
        x = np.linspace(0, 1, 17)
    m = F.MeshTet.init_tensor(x, x, x)
    kw = {}
    if case == 0:
        b = F.Basis(m, F.ElementVector(F.ElementTetP2()))
        X = b.doflocs
        u = 0.05 * np.sin(np.pi * X[0]) * np.cos(np.pi * X[1]) * (1 + X[2])
        kw["w"] = b.interpolate(u)

        def form(du, v, w):
            G = H.grad(w["w"])
            Fd = G + H.identity(G)
            Finv = H.inv(Fd)
            FinvT = H.transpose(Finv)
            J = H.det(Fd)
            gdu = H.grad(du)
            A = H.mul(H.mul(FinvT, H.transpose(gdu)), FinvT)
            dP = mu * gdu + mu * A + lmbda * H.trace(H.mul(Finv, gdu)) * FinvT - lmbda * np.log(J) * A
            return H.ddot(dP, H.grad(v))
    elif case == 1:
        b = F.Basis(m, F.ElementVector(F.ElementTetP2()))

        def form(u, v, w):
            e, f = H.sym_grad(u), H.sym_grad(v)
            return 2 * mu * H.ddot(e, f) + lmbda * H.trace(e) * H.trace(f)
    elif case in (2, 3):
        b = F.Basis(m, F.ElementTetP1() if case == 2 else F.ElementTetP2())

        def form(u, v, w):
            return H.dot(H.grad(u), H.grad(v))
    else:
        b = F.Basis(m, F.ElementVector(F.ElementTetP2()) * F.ElementTetP1())

        def form(u, p, v, q, w):
            return H.ddot(H.grad(u), H.grad(v)) - H.div(v) * p - H.div(u) * q

    return form, b, kw


def worker(case, reps, lib):
    import numpy as np
    out = {}
    if lib == "skfemx":
        import skfemx as F
        form, b, kw = setup("skfemx", case)
        b.N
        bf0 = F.BilinearForm(form)
        if os.environ.get("SKFEMX_BENCH_MODELS") and case in (1, 2, 3):
            # the predefined forms of skfemx.models, with handwritten kernels
            from skfemx.models import laplace, linear_elasticity
            bf0 = linear_elasticity(lmbda, mu) if case == 1 else laplace
        for cache in (False, True):
            bf = bf0
            bf.assemble(b, cache=cache, **kw).evaluate()      # compile + (cached) pattern
            best = float("inf")
            for _ in range(reps):
                t = time.perf_counter()
                A = bf.assemble(b, cache=cache, **kw).evaluate()
                best = min(best, time.perf_counter() - t)
            out["cached" if cache else "oneshot"] = best
        out["nnz"] = int(A.nnz)
        d = np.asarray(A.csr()[0])
        out["fro"] = float(np.sqrt(np.dot(d, d)))
    else:
        import skfem
        form, b, kw = setup("skfem", case)
        try:
            from skfem.experimental.cforms import CBilinearForm
            nt = int(os.environ.get("RAYON_NUM_THREADS", "0"))
            bf = CBilinearForm(form, nthreads=nt, cache_sparsity=True)
            kind = "cforms"
        except Exception:
            if case == 0:
                print("RESULT " + json.dumps({"skipped": True}))
                return
            bf, kind = skfem.BilinearForm(form), "skfem"
        bf.assemble(b, **kw)
        best = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            A = bf.assemble(b, **kw)
            best = min(best, time.perf_counter() - t)
        out = dict(kind=kind, cached=best, nnz=int(A.nnz), fro=float(np.sqrt((A.data ** 2).sum())))
    print("RESULT " + json.dumps(out), flush=True)


def run(case, reps, lib, nt):
    if sys.platform == "emscripten":
        # no subprocesses (and no threads) in Pyodide: run in-process
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            worker(case, reps, lib)
        line = [ln for ln in buf.getvalue().splitlines() if ln.startswith("RESULT ")]
        return json.loads(line[0][7:]) if line else {"error": buf.getvalue()[-1500:]}
    env = dict(os.environ, RAYON_NUM_THREADS=str(nt), SKFEMX_PROFILE="1")
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", f"{case},{lib}", "--reps", str(reps)],
                       env=env, capture_output=True, text=True)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    if p.returncode or not line:
        return {"error": p.stderr[-1500:]}
    r = json.loads(line[0][7:])
    loops = [float(x) for x in re.findall(r"(?:core assembly|element loop): ([0-9.]+) ms", p.stderr)]
    if loops:
        r["element_loop"] = min(loops) / 1e3
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cases")
    ap.add_argument("--threads", help="comma-separated thread counts (default 1 and cpu_count)")
    ap.add_argument("--json")
    ap.add_argument("--models", action="store_true",
                    help="skfemx assembles cases 1-3 with skfemx.models (handwritten kernels)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.models:
        os.environ["SKFEMX_BENCH_MODELS"] = "1"
    if a.worker:
        c, lib = a.worker.split(",")
        return worker(int(c), a.reps, lib)
    ncpu = os.cpu_count() or 1
    threads = [int(s) for s in a.threads.split(",")] if a.threads else sorted({1, ncpu})
    if sys.platform == "emscripten":
        threads = [1]
    cases = [int(s) for s in a.cases.split(",")] if a.cases else list(range(len(CASES)))
    import platform
    print(f"# bilinear assembly (ms) | {platform.system()} {platform.machine()} | {ncpu} logical CPUs")
    print(f"{'case':42s} {'thr':>3s} | {'core':>9s} {'one-shot':>9s} {'cached':>9s} | {'reference':>10s} {'ref ms':>9s}")
    results = []
    for c in cases:
        for nt in threads:
            r = run(c, a.reps, "skfemx", nt)
            ref = run(c, a.reps, "skfem", nt)
            results.append(dict(case=CASES[c], threads=nt, skfemx=r, reference=ref))
            if "error" in r:
                print(f"{CASES[c]:42s} {nt:3d} | skfemx failed: {r['error']}")
                continue
            el = f"{1e3 * r['element_loop']:9.1f}" if "element_loop" in r else f"{'':9s}"
            if "cached" in ref:
                rs = f"{ref['kind']:>10s} {1e3 * ref['cached']:9.1f}"
                if ref["nnz"] != r["nnz"] or abs(ref["fro"] / r["fro"] - 1) > 1e-10:
                    rs += f"  (MISMATCH nnz {ref['nnz']} vs {r['nnz']})"
            else:
                rs = f"{'skipped':>10s}"
            print(f"{CASES[c]:42s} {nt:3d} | {el} {1e3 * r['oneshot']:9.1f} {1e3 * r['cached']:9.1f} | {rs}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(cpu_count=ncpu, results=results), f, indent=1)


if __name__ == "__main__":
    main()
