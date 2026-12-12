# label: Nonlinear · Newton with cache=True
# -div((1 + u) grad u) = 1 by Newton's method (scikit-fem docs/examples/ex54.py).
# NonlinearForm is linearised symbolically in Rust; cache=True keeps the
# sparsity pattern fixed so every solve reuses faer's symbolic factorisation.
import numpy as np
from skfemx import *
from skfemx.autodiff import NonlinearForm
from skfemx.autodiff.helpers import dot, grad
from skfemx._core import solver_stats, clear_symbolic_cache

clear_symbolic_cache()   # reset the counters printed below
m = MeshHex.init_tensor(np.linspace(0, 5, 20), np.linspace(0, 1, 6),
                        np.linspace(0, 1, 6)).with_defaults()
basis = Basis(m, ElementHex1())

@NonlinearForm
def nonlinf(u, v, _):
    return dot((u + 1) * grad(u), grad(v)) - 1. * v

@Functional
def l2(w):
    return w['u'] ** 2

x = basis.zeros()
for itr in range(50):
    J, f = nonlinf.assemble(basis, x=x, cache=True)
    dx = solve(*condense(J, f, D=basis.get_dofs({'left', 'right'})))
    res = np.sqrt(float(l2.assemble(basis, u=dx)))
    print(f"iteration {itr}: |dx| = {res:.3e}")
    if res < 1e-8:
        break
    x += dx
built, reused, _ = solver_stats()
print(f"max u = {x.max():.6f}; symbolic factorisations built {built}, reused {reused}")
