"""Assembly of every element family: skfemx against scikit-fem's compiled
``skfem.experimental.cforms.CBilinearForm(cache_sparsity=True)``.

For each family a mesh of 10^4..10^5 elements and a typical form (H1:
``dot(grad(u), grad(v)) + u * v``; H(div): ``dot(u, v) + div(u) * div(v)``;
H(curl): ``dot(u, v) + dot(curl(u), curl(v))``), the best of ``--reps``
assemblies with a cached sparsity pattern (skfemx ``cache=True``) after a
warm-up, on the same mesh; ``same`` compares the Frobenius norms of the two
matrices (they are numbered differently). Without a C compiler or
scikit-fem master the reference is plain ``skfem.BilinearForm``.

    python benchmarks/families.py [--threads 1] [--reps 5] [--cases "P1 tri,RT1 tet"] [--json out.json]
"""
import argparse
import json
import os
import sys
import time
import warnings

CASES = [
    ("P1 tri", "MeshTri", 8, ("ElementTriP1",), "h1"),
    ("P2 tri", "MeshTri", 7, ("ElementTriP2",), "h1"),
    ("P3 tri (nodal, permuted edges)", "MeshTri", 6, ("ElementTriP3",), "h1"),
    ("TriP(5) hierarchical", "MeshTri", 5, ("ElementTriP", 5), "h1"),
    ("Mini tri", "MeshTri", 7, ("ElementTriMini",), "h1"),
    ("P1 tet", "MeshTet", 5, ("ElementTetP1",), "h1"),
    ("P2 tet", "MeshTet", 4, ("ElementTetP2",), "h1"),
    ("TetP(3)", "MeshTet", 3, ("ElementTetP", 3), "h1"),
    ("TetP(4) (face matrices)", "MeshTet", 3, ("ElementTetP", 4), "h1"),
    ("CCR tet", "MeshTet", 3, ("ElementTetCCR",), "h1"),
    ("Q2 quad", "MeshQuad", 6, ("ElementQuad2",), "h1"),
    ("QuadP(4)", "MeshQuad", 5, ("ElementQuadP", 4), "h1"),
    ("Q1 hex", "MeshHex", 5, ("ElementHex1",), "h1"),
    ("Q2 hex", "MeshHex", 4, ("ElementHex2",), "h1"),
    ("RT1 tri", "MeshTri", 8, ("ElementTriRT1",), "hdiv"),
    ("TriRT(3)", "MeshTri", 6, ("ElementTriRT", 3), "hdiv"),
    ("TriBDM(2)", "MeshTri", 6, ("ElementTriBDM", 2), "hdiv"),
    ("RT1 tet", "MeshTet", 5, ("ElementTetRT1",), "hdiv"),
    ("RT1 quad", "MeshQuad", 8, ("ElementQuadRT1",), "hdiv"),
    ("RT1 hex", "MeshHex", 5, ("ElementHexRT1",), "hdiv"),
    ("N1 tri", "MeshTri", 8, ("ElementTriN1",), "hcurl2"),
    ("N1 tet", "MeshTet", 5, ("ElementTetN1",), "hcurl3"),
    ("N2 tet", "MeshTet", 4, ("ElementTetN2",), "hcurl3"),
    ("N1 quad", "MeshQuad", 8, ("ElementQuadN1",), "hcurl2"),
    ("N1 hex", "MeshHex", 5, ("ElementHexN1",), "hcurl3"),
    ("N2 hex", "MeshHex", 3, ("ElementHexN2",), "hcurl3"),
]


def form(H, kind):
    if kind == "h1":
        return lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + u * v
    if kind == "hdiv":
        return lambda u, v, w: H.dot(u, v) + H.div(u) * H.div(v)
    if kind == "hcurl2":
        return lambda u, v, w: H.dot(u, v) + H.curl(u) * H.curl(v)
    return lambda u, v, w: H.dot(u, v) + H.dot(H.curl(u), H.curl(v))


def best(f, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return 1e3 * min(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cases", help="comma-separated substrings of the case names")
    ap.add_argument("--json")
    args = ap.parse_args()
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    warnings.simplefilter("ignore")
    import numpy as np
    import skfem
    import skfem.helpers as SH
    import skfemx as fx
    import skfemx.helpers as XH
    try:
        from skfem.experimental.cforms import CBilinearForm
        ref = "cforms"
    except ImportError:
        CBilinearForm, ref = None, "skfem"
    only = args.cases.split(",") if args.cases else None
    print(f"# {args.threads} thread(s), reference: {ref}; ms, best of {args.reps}")
    print(f"{'case':32s} {'N':>8s} | {ref:>9s} {'skfemx':>9s} {'ratio':>6s} | same")
    rows = []
    for label, M, n, (ename, *eargs), kind in CASES:
        if only and not any(o.strip() in label for o in only):
            continue
        sm = getattr(skfem, M)().refined(n)
        bs = skfem.Basis(sm, getattr(skfem, ename)(*eargs))
        bx = fx.Basis(getattr(fx, M)(sm.p, sm.t), getattr(fx, ename)(*eargs))
        sf = CBilinearForm(form(SH, kind), nthreads=args.threads, cache_sparsity=True) if CBilinearForm else \
            skfem.BilinearForm(form(SH, kind))
        A = sf.assemble(bs)
        ts = best(lambda: sf.assemble(bs), args.reps)
        xf = fx.BilinearForm(form(XH, kind))
        B = xf.assemble(bx, cache=True).evaluate()
        tx = best(lambda: xf.assemble(bx, cache=True).evaluate(), args.reps)
        fa, fb = np.sqrt((A.data ** 2).sum()), np.linalg.norm(np.asarray(B.csr()[0]))
        same = bool(abs(fa - fb) < 1e-9 * fa)
        rows.append(dict(case=label, N=int(bs.N), reference=ts, skfemx=tx, same=same))
        print(f"{label:32s} {bs.N:8d} | {ts:9.1f} {tx:9.1f} {tx / ts:6.2f} | {same}", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(threads=args.threads, reference=ref, rows=rows), f, indent=1)
    return 0 if all(r["same"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
