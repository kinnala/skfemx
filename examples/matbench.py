"""Benchmark: symbolic tape vs hyper-dual tape vs compiled num-dual vs analytic,
for W(F), dW/dF (9) and d2W/dF2 (45 unique) at many quadrature points."""
import time
import numpy as np
from skfemx import _core
from skfemx.expr import FunctionExpr, serialize
from skfemx.helpers import det, eye, mul, trace, transpose, ddot, dot

MU, LAM = 1.0, 10.0

def neohooke(F):
    lnJ = np.log(det(F))
    return 0.5 * MU * (ddot(F, F) - 3) - MU * lnJ + 0.5 * LAM * lnJ ** 2

def aniso(F):
    c10, c01, k1, k2, kappa = 1.0, 0.5, 2.0, 3.0, 100.0
    a = np.array([1, 1, 0]) / np.sqrt(2)
    C = mul(transpose(F), F)
    J = det(F)
    I1 = trace(C)
    I2 = 0.5 * (I1 ** 2 - ddot(C, C))
    I4 = dot(a, mul(C, a))
    I1b, I2b = I1 * J ** (-2.0 / 3.0), I2 * J ** (-4.0 / 3.0)
    return c10 * (I1b - 3) + c01 * (I2b - 3) + k1 / (2 * k2) * (np.exp(k2 * (I4 - 1) ** 2) - 1) + 0.5 * kappa * (J - 1) ** 2

def compile_model(W):
    t = time.perf_counter()
    u = FunctionExpr("field", 0, 3, 3, True, field=0)
    nodes, root = serialize(W(eye(1.0, 3) + u.grad))
    form = _core.compile_energy(nodes, root)
    return form, time.perf_counter() - t

rng = np.random.default_rng(0)
npts = 200_000
X = (np.eye(3).ravel() + 0.2 * rng.uniform(-1, 1, (npts, 9))).copy()
assert (np.linalg.det(X.reshape(-1, 3, 3)) > 0).all()

for name, W in [("neohooke", neohooke), ("aniso", aniso)]:
    form, tc = compile_model(W)
    dlen, plen = form.tape_lengths
    print(f"\n== {name}: compile {tc*1e3:.1f} ms; primal tape {plen} instr, derivative tape {dlen} instr ({dlen/plen:.1f}x)")
    methods = ["tape", "dual", "hd-compiled", "numdual"] + (["analytic"] if name == "neohooke" else [])
    ref = None
    res = {}
    for m in methods:
        best = 1e9
        for _ in range(3):
            inp = X - np.eye(3).ravel() if m in ('tape', 'dual') else X  # tape inputs are grad u, F = I + grad u
            out, t = _core.bench_energy(form, name, m, np.ascontiguousarray(inp))
            best = min(best, t)
        res[m] = best
        if ref is None:
            ref = out
        err = np.abs(out - ref).max() / np.abs(ref).max()
        print(f"  {m:11s} {best*1e9/npts:8.1f} ns/point   max rel diff vs tape {err:.1e}")
    print("  speed relative to tape: " + ", ".join(f"{m} {res['tape']/res[m]:.2f}x" for m in methods))
