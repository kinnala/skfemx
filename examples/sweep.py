import numpy as np, time
from skfemx import _core
from skfemx.expr import FunctionExpr, serialize
from skfemx.helpers import det, eye, mul, transpose, ddot, dot, trace
exec(open("matbench.py").read().split("rng =")[0].split("def compile_model")[0])  # neohooke/aniso defs
def fibres(m):
    def W(F):
        C = mul(transpose(F), F); J = det(F)
        out = (trace(C) * J ** (-2.0 / 3.0) - 3) + 50 * (J - 1) ** 2
        for k in range(m):
            th = np.pi * k / m
            a = np.array([np.cos(th), np.sin(th), 0.3]) / np.sqrt(1.09)
            e = dot(a, mul(C, a)) - 1
            out = out + (np.exp((1 + 0.1 * k) * e ** 2) - 1)
        return out
    return W
rng = np.random.default_rng(0)
G = np.ascontiguousarray(0.2 * rng.uniform(-1, 1, (50_000, 9)))
print(" fibres | primal instr | deriv instr | ratio |  tape ns/pt | dual ns/pt | dual/tape speed")
for m in (1, 2, 4, 8, 16):
    u = FunctionExpr("field", 0, 3, 3, True, field=0)
    t0 = time.perf_counter(); nodes, root = serialize(fibres(m)(eye(1.0, 3) + u.grad)); form = _core.compile_energy(nodes, root); tc = time.perf_counter() - t0
    d, p = form.tape_lengths
    tt = min(_core.bench_energy(form, "", "tape", G)[1] for _ in range(3))
    td = min(_core.bench_energy(form, "", "dual", G)[1] for _ in range(3))
    o1 = _core.bench_energy(form, "", "tape", G)[0]; o2 = _core.bench_energy(form, "", "dual", G)[0]
    assert np.abs(o1 - o2).max() / np.abs(o1).max() < 1e-12
    print(f"  {m:5d} | {p:12d} | {d:11d} | {d/p:5.1f} | {tt*1e9/len(G):10.0f} | {td*1e9/len(G):10.0f} | {tt/td:6.2f}x   (compile {tc*1e3:.0f} ms)")
