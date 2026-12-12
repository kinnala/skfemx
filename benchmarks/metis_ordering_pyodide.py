# runs inside Pyodide: own ND vs built-in METIS vs AMD, skfemx Cholesky
import os, time, json
import numpy as np
import skfem as fem
from skfem.helpers import grad, dot, sym_grad, ddot, trace
import skfemx._core as core


def laplace(u, v, w):
    return dot(grad(u), grad(v))


def elasticity(u, v, w):
    e, f = sym_grad(u), sym_grad(v)
    return 2 * ddot(e, f) + trace(e) * trace(f)


cases = [
    ("Tet P1 Laplace", lambda: (fem.MeshTet().refined(5), fem.ElementTetP1(), laplace)),
    ("Tet P2 Laplace", lambda: (fem.MeshTet().refined(4), fem.ElementTetP2(), laplace)),
    ("Hex Q1 elasticity", lambda: (fem.MeshHex().refined(4), fem.ElementVector(fem.ElementHex1()), elasticity)),
    ("Hex Q2 Laplace", lambda: (fem.MeshHex().refined(4), fem.ElementHex2(), laplace)),
    ("Tet P1 beam 8:1:1", lambda: (fem.MeshTet.init_tensor(np.linspace(0, 8, 161), np.linspace(0, 1, 21), np.linspace(0, 1, 21)), fem.ElementTetP1(), laplace)),
    ("Tet P2 elasticity", lambda: (fem.MeshTet().refined(4), fem.ElementVector(fem.ElementTetP2()), elasticity)),
]
rows = []
for label, mk in cases:
    m, e, form = mk()
    basis = fem.Basis(m, e)
    A = fem.BilinearForm(form).assemble(basis)
    I = basis.complement_dofs(basis.get_dofs().all())
    A = A[I][:, I].tocsc()
    A.sort_indices()
    C = A.tocoo()
    M = core.SparseMatrix.from_triplets(A.shape[0], A.shape[1], C.row.tolist(), C.col.tolist(), C.data.tolist())
    b = [1.0] * A.shape[0]
    for name, env in [("skfemx auto", ""), ("skfemx ND", "nd"), ("METIS in skfemx", "metis"), ("AMD", "amd")]:
        os.environ["SKFEMX_ORDERING"] = env
        o, nnzl, fl, ns, ta, tf, ts, res = M.bench_cholesky(b, None, 2)
        r = dict(case=label, n=A.shape[0], method=name, picked=o, nnzL=nnzl, flops=fl, t_analyze=ta, t_factor=tf, t_solve=ts, res=res)
        rows.append(r)
        print(f"{label:<20} n={r['n']:>6} {name:<16} [{o:<5}] nnzL={nnzl/1e6:6.2f}M flops={fl/1e9:7.2f}G analyze={ta*1e3:6.0f}ms factor={tf*1e3:7.0f}ms solve={ts*1e3:5.0f}ms res={res:.0e}", flush=True)
    del os.environ["SKFEMX_ORDERING"]
print("JSON" + json.dumps(rows))
