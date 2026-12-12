# label: Stokes · Taylor–Hood (ElementComposite)
# Stokes flow driven by a body force: Taylor-Hood P2-P1 with ElementComposite
import numpy as np
from skfemx import *
from skfemx.helpers import ddot, div, grad

m = MeshTri.init_sqsymmetric().refined(4)
basis = Basis(m, ElementVector(ElementTriP2()) * ElementTriP1(), intorder=4)

@BilinearForm
def stokes(u, p, v, q, w):
    return ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q

@LinearForm
def force(v, q, w):
    return np.sin(np.pi * w.x[0]) * v[1]

x = solve(*condense(stokes.assemble(basis), force.assemble(basis),
                    D=basis.get_dofs().all(["u^1^1", "u^2^1"])))
(u, ubasis), (p, pbasis) = basis.split(x)
print(f"{basis.N} dofs, max |u| = {np.abs(u).max():.4e}, pressure range = {np.ptp(p):.4f}")
