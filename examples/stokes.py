"""Taylor-Hood Stokes flow driven by a body force, with ElementComposite.

Runs unchanged under scikit-fem by replacing ``skfemx`` with ``skfem``.
"""

import numpy as np

from skfemx import Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, LinearForm, MeshTri, condense, solve
from skfemx.helpers import ddot, div, grad

mesh = MeshTri().refined(5)
element = ElementVector(ElementTriP2()) * ElementTriP1()
basis = Basis(mesh, element, intorder=4)


@BilinearForm
def stokes(u, p, v, q, w):
    return ddot(grad(u), grad(v)) - div(v) * p - div(u) * q - 1e-8 * p * q


@LinearForm
def body_force(v, q, w):
    return np.sin(np.pi * w.x[0]) * v[1]


A = stokes.assemble(basis)          # lazy
f = body_force.assemble(basis)      # lazy
D = basis.get_dofs().all(["u^1^1", "u^2^1"])  # no-slip; lazy
print(A)

x = solve(*condense(A, f, D=D))     # assembly + sparse LU (both in Rust) happen here
(u, ubasis), (p, pbasis) = basis.split(x)
print(A)
print(f"dofs: {basis.N}, max |u| = {np.abs(u).max():.6e}, pressure range = {np.ptp(p):.6e}")
