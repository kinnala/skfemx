# label: Elasticity · Q2 hexahedra (ElementVector)
# Linear elasticity of a cantilever, vector Q2 hexahedra
import numpy as np
from skfemx import *
from skfemx.helpers import ddot, sym_grad, trace

m = MeshHex.init_tensor(np.linspace(0, 4, 9), np.linspace(0, 1, 3), np.linspace(0, 1, 3)).with_defaults()
basis = Basis(m, ElementVector(ElementHex2()))
lam, mu = 1.0, 1.0

@BilinearForm
def elasticity(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2 * mu * ddot(eu, ev) + lam * trace(eu) * trace(ev)

@LinearForm
def gravity(v, w):
    return -0.001 * v[2]

u = solve(*condense(elasticity.assemble(basis), gravity.assemble(basis),
                    D=basis.get_dofs('left')))
print(f"{basis.N} dofs, tip deflection {u.min():.5f}")
