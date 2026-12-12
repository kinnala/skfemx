"""Does METIS nested dissection beat skfemx's own ordering on 3D problems?

Matrices are assembled with scikit-fem (identical to skfemx's), Dirichlet DOFs
condensed out, and factored with skfemx's own supernodal Cholesky under
(a) skfemx's automatic ordering, (b) skfemx ND forced, (c) AMD forced,
(d) METIS NodeND on the DOF graph, (e) METIS on the node graph expanded to DOF blocks.
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
import pymetis
import skfem as fem
from skfem.helpers import grad, dot, sym_grad, ddot, trace, eye
import skfemx._core as core


def laplace(u, v, w):
    return dot(grad(u), grad(v))


def elasticity(u, v, w):
    eps_u, eps_v = sym_grad(u), sym_grad(v)
    return 2 * ddot(eps_u, eps_v) + trace(eps_u) * trace(eps_v)


def cases():
    yield "Tet P1 Laplace", lambda: (fem.MeshTet().refined(5), fem.ElementTetP1(), laplace, 1)
    yield "Tet P1 Laplace", lambda: (fem.MeshTet().refined(6), fem.ElementTetP1(), laplace, 1)
    yield "Tet P2 Laplace", lambda: (fem.MeshTet().refined(4), fem.ElementTetP2(), laplace, 1)
    yield "Tet P2 Laplace", lambda: (fem.MeshTet().refined(5), fem.ElementTetP2(), laplace, 1)
    yield "Hex Q1 elasticity", lambda: (fem.MeshHex().refined(4), fem.ElementVector(fem.ElementHex1()), elasticity, 3)
    yield "Hex Q1 elasticity", lambda: (fem.MeshHex.init_tensor(*(np.linspace(0, 1, 33),) * 3), fem.ElementVector(fem.ElementHex1()), elasticity, 3)
    yield "Tet P2 elasticity", lambda: (fem.MeshTet().refined(4), fem.ElementVector(fem.ElementTetP2()), elasticity, 3)
    yield "Hex Q2 Laplace", lambda: (fem.MeshHex().refined(4), fem.ElementHex2(), laplace, 1)
    # elongated beam: 2 good separators along the axis, very different from a cube
    yield "Tet P1 beam 8:1:1", lambda: (fem.MeshTet.init_tensor(np.linspace(0, 8, 161), np.linspace(0, 1, 21), np.linspace(0, 1, 21)), fem.ElementTetP1(), laplace, 1)


def pattern(A):
    """structural graph of A (explicit zeros kept, symmetrized, no diagonal)"""
    G = A.tocsr().copy()
    G.data[:] = 1.0
    G = (G + G.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()  # removes only the diagonal now
    G.data[:] = 1.0
    G.sort_indices()
    return G


def metis_order(A, vec=1):
    """METIS NodeND; vec>1 orders the node graph and expands to DOF blocks."""
    n = A.shape[0]
    G = A.tocsr()
    if vec > 1:
        # skfem vector DOFs are interleaved per node: dof = vec*node + c for nodal elements
        # build node graph by collapsing groups of `vec` consecutive (after condensation we
        # keep the mapping explicitly, see caller) -> handled by passing block ids
        raise NotImplementedError
    G = pattern(A)
    t = time.perf_counter()
    perm, iperm = pymetis.nested_dissection(xadj=G.indptr, adjncy=G.indices)
    return np.asarray(perm), time.perf_counter() - t


def metis_block_order(A, blk):
    """Order a compressed graph whose vertices are DOF groups `blk` (array of group ids)."""
    nb = blk.max() + 1
    P = sp.csr_matrix((np.ones(len(blk)), (blk, np.arange(len(blk)))), shape=(nb, len(blk)))
    S = (P @ pattern(A) @ P.T).tocsr()
    S = S - sp.diags(S.diagonal())
    S.eliminate_zeros()
    S.sort_indices()
    t = time.perf_counter()
    perm, _ = pymetis.nested_dissection(xadj=S.indptr, adjncy=S.indices)
    dt = time.perf_counter() - t
    members = [[] for _ in range(nb)]
    for d, g in enumerate(blk):
        members[g].append(d)
    order = np.array([d for g in perm for d in members[g]])
    return order, dt


def to_core(A):
    A = A.tocsc()
    A.sort_indices()
    C = A.tocoo()
    return core.SparseMatrix.from_triplets(A.shape[0], A.shape[1], C.row.tolist(), C.col.tolist(), C.data.tolist())


def run_one(label, mk, reps):
    m, e, form, vec = mk()
    basis = fem.Basis(m, e)
    A = fem.BilinearForm(form).assemble(basis)
    D = basis.get_dofs().all()
    I = basis.complement_dofs(D)
    A = A[I][:, I].tocsc()
    n = A.shape[0]
    b = np.ones(n)
    M = to_core(A)
    rows = []

    def rec(name, order=None, env=None, t_order=None):
        old = os.environ.get("SKFEMX_ORDERING")
        if env:
            os.environ["SKFEMX_ORDERING"] = env
        try:
            r = M.bench_cholesky(b.tolist(), None if order is None else [int(i) for i in order], reps)
        finally:
            if env:
                if old is None:
                    del os.environ["SKFEMX_ORDERING"]
                else:
                    os.environ["SKFEMX_ORDERING"] = old
        ordname, nnzl, fl, ns, ta, tf, ts, res = r
        rows.append(dict(case=label, n=n, nnzA=A.nnz, method=name, picked=ordname, nnzL=nnzl, flops=fl,
                         t_order=t_order if t_order is not None else ta, t_analyze=ta, t_factor=tf, t_solve=ts, res=res))

    rec("skfemx auto")
    rec("skfemx ND", env="nd")
    rec("METIS in skfemx", env="metis")
    if os.environ.get("AUTO_ONLY"):
        return rows
    if n <= 60000:
        rec("AMD", env="amd")
    o, dt = metis_order(A)
    rec("METIS (DOF graph)", order=o, t_order=dt)
    if vec > 1:
        # group DOFs by node: skfem ElementVector numbers components of a node consecutively
        dofs_of_node = basis.nodal_dofs  # shape (vec, nnodes)
        grp = np.empty(basis.N, dtype=np.int64)
        for c in range(vec):
            grp[dofs_of_node[c]] = np.arange(dofs_of_node.shape[1])
        # non-nodal (edge/facet/interior) dofs: group by entity similarly
        nxt = dofs_of_node.shape[1]
        for attr in ("edge_dofs", "facet_dofs", "interior_dofs"):
            arr = getattr(basis, attr)
            if arr.size:
                k = arr.shape[0] // vec
                for j in range(k):
                    for c in range(vec):
                        grp[arr[j * vec + c]] = nxt + np.arange(arr.shape[1])
                    nxt += arr.shape[1]
        g = grp[I]
        _, g = np.unique(g, return_inverse=True)
        o, dt = metis_block_order(A, g)
        rec("METIS (node graph)", order=o, t_order=dt)
    return rows


if __name__ == "__main__":
    reps = int(os.environ.get("REPS", "3"))
    only = sys.argv[1:]  # indices
    allrows = []
    for i, (label, mk) in enumerate(cases()):
        if only and str(i) not in only:
            continue
        rows = run_one(label, mk, reps)
        for r in rows:
            print(f"{i} {r['case']:<20} n={r['n']:>7} {r['method']:<19} [{r['picked']:<4}] nnzL={r['nnzL']/1e6:7.2f}M "
                  f"flops={r['flops']/1e9:8.2f}G order={r['t_order']*1e3:7.0f}ms analyze={r['t_analyze']*1e3:7.0f}ms "
                  f"factor={r['t_factor']*1e3:8.0f}ms solve={r['t_solve']*1e3:6.0f}ms res={r['res']:.1e}", flush=True)
        allrows += rows
    import json
    json.dump(allrows, open(os.environ.get("OUT", "/home/claude/bench_metis/native.json"), "w"), indent=1)
