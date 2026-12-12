"""Newton's method for -div((1 + u^2) grad u) = f on hexahedral Q2 elements.

The previous iterate is passed to the forms as a dof vector (interpolated at
the quadrature points in Rust).
"""

import numpy as np

from skfemx import Basis, BilinearForm, ElementHex2, Functional, LinearForm, MeshHex, condense, solve
from skfemx.helpers import dot, grad

mesh = MeshHex().refined(3)
basis = Basis(mesh, ElementHex2())


@BilinearForm
def jacobian(du, v, w):
    u = w["u"]
    return (1 + u ** 2) * dot(grad(du), grad(v)) + 2 * u * du * dot(grad(u), grad(v))


@LinearForm
def residual(v, w):
    u = w["u"]
    return (1 + u ** 2) * dot(grad(u), grad(v)) - 20.0 * v


energy = Functional(lambda w: w["u"] ** 2)

x = np.zeros(basis.N)
D = basis.get_dofs()
for it in range(20):
    dx = solve(*condense(jacobian.assemble(basis, u=x), -residual.assemble(basis, u=x), D=D))
    x += dx
    print(f"iteration {it}: |dx| = {np.linalg.norm(dx):.3e}")
    if np.linalg.norm(dx) < 1e-10:
        break
print(f"||u||_L2 = {np.sqrt(float(energy.assemble(basis, u=x))):.10f}")
