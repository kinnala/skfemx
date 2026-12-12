# label: Heat · convective boundary (FacetBasis)
# Steady heat conduction in a plate: heat source in the middle, the left
# edge held at 0, convection h (T - T_inf) on the other edges via FacetBasis
import numpy as np
from skfemx import *
from skfemx.helpers import dot, grad

m = MeshQuad.init_tensor(np.linspace(0, 2, 41), np.linspace(0, 1, 21)).with_defaults()
e = ElementQuad2()
basis = Basis(m, e)
fbasis = FacetBasis(m, e, facets={'right', 'top', 'bottom'})
h, T_inf = 5.0, 0.2

@BilinearForm
def conduction(u, v, w):
    return dot(grad(u), grad(v))

@BilinearForm
def convection(u, v, w):
    return h * u * v

@LinearForm
def source(v, w):
    r2 = (w.x[0] - 1.0) ** 2 + (w.x[1] - 0.5) ** 2
    return 50 * np.exp(-r2 / 0.02) * v

@LinearForm
def ambient(v, w):
    return h * T_inf * v

A = conduction.assemble(basis) + convection.assemble(fbasis)
f = source.assemble(basis) + ambient.assemble(fbasis)
T = solve(*condense(A, f, D=basis.get_dofs('left')))

heat_out = Functional(lambda w: h * (w['T'] - T_inf)).assemble(fbasis, T=T)
print(f"{basis.N} dofs, max T = {T.max():.4f}, heat to the air = {float(heat_out):.4f}")
