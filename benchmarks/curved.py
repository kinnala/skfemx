"""Assembly on quadratic (isoparametric) and embedded (surface) meshes
against linear meshes of the same size, and against scikit-fem.

Each case assembles the stiffness plus mass matrix of P2 (or P1) elements;
times are the best of ``--reps`` runs of the whole bilinear-form assembly
(``cache=True`` pattern, so this is the element loop and the scatter), with
one thread unless ``--threads`` says otherwise.

    python benchmarks/curved.py [--reps 5] [--threads 1]
"""
import argparse
import os
import time


def cases(lib):
    import numpy as np
    F = lib
    out = []
    # tetrahedra: P2 on a linear mesh and on a quadratic (curved) mesh of
    # the same topology
    ball = F.MeshTet1.init_ball(4)
    out.append(("P2 on MeshTet1 (ball r4)", ball, F.ElementTetP2()))
    out.append(("P2 on MeshTet2 (ball r4)", F.MeshTet2.init_ball(4), F.ElementTetP2()))
    # triangles: a flat disk against the sphere surface in 3D, same number
    # of elements (the sphere from init_sphere(n) has 48 * 4^n triangles)
    n = 5
    sphere = F.MeshTri1.init_sphere(n)
    x = np.linspace(0, 1, 2 + int(np.sqrt(48 * 4 ** n / 2)))
    flat = F.MeshTri1.init_tensor(x, x)
    out.append((f"P1 on flat MeshTri1 ({flat.nelements} tris)", flat, F.ElementTriP1()))
    out.append((f"P1 on MeshTri1 sphere in 3D ({sphere.nelements})", sphere, F.ElementTriP1()))
    out.append((f"P2 on flat MeshTri1 ({flat.nelements} tris)", flat, F.ElementTriP2()))
    out.append((f"P2 on MeshTri1 sphere in 3D ({sphere.nelements})", sphere, F.ElementTriP2()))
    out.append((f"P2 on MeshTri2 sphere in 3D ({sphere.nelements})", F.MeshTri2.init_sphere(n), F.ElementTriP2()))
    return out


def run(lib, reps):
    import importlib
    H = importlib.import_module(lib.__name__ + ".helpers")
    a = lib.BilinearForm(lambda u, v, w: H.dot(H.grad(u), H.grad(v)) + u * v)
    rows = []
    for name, m, e in cases(lib):
        b = lib.Basis(m, e)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            A = a.assemble(b, cache=True) if lib.__name__ == "skfemx" else a.assemble(b)
            if hasattr(A, "evaluate"):
                A = A.evaluate()
            ts.append(time.perf_counter() - t)
        rows.append((name, b.N, min(ts) * 1e3))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
    import skfemx
    ours = run(skfemx, args.reps)
    try:
        import skfem
        theirs = {r[0]: r[2] for r in run(skfem, max(1, args.reps // 2))}
    except ImportError:
        theirs = {}
    print(f"# assembly of stiffness + mass (ms), {os.environ['RAYON_NUM_THREADS']} thread(s)")
    print(f"{'case':48s} {'dofs':>8s} {'skfemx':>9s} {'scikit-fem':>11s}")
    for name, n, t in ours:
        ref = theirs.get(name)
        refs = "-" if ref is None else f"{ref:.1f}"
        print(f"{name:48s} {n:8d} {t:9.1f} {refs:>11s}")


if __name__ == "__main__":
    main()
