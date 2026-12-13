"""The Laplace-Beltrami equation on the unit sphere, a surface PDE.

-Δ_Γ u + u = f on the sphere, with f = 7 x y: u = x y is a spherical
harmonic of degree 2 (-Δ_Γ u = 6 u). The sphere is a curved quadratic
triangle mesh in 3D (MeshTri2.init_sphere), the gradients in the form are
tangential, and the error decreases at the rate of P2 elements on quadratic
geometry (h^3 in L2).

Runs unchanged under scikit-fem (master, with MappingManifold) by replacing
``skfemx`` with ``skfem``.
"""

import numpy as np

from skfemx import Basis, BilinearForm, ElementTriP2, Functional, LinearForm, MeshTri2, solve
from skfemx.helpers import dot, grad


@BilinearForm
def a(u, v, w):
    return dot(grad(u), grad(v)) + u * v


@LinearForm
def rhs(v, w):
    return 7.0 * w.x[0] * w.x[1] * v


@Functional
def l2err(w):
    return (w.u - w.x[0] * w.x[1]) ** 2


errs = []
for nrefs in (1, 2, 3, 4):
    m = MeshTri2.init_sphere(nrefs)
    basis = Basis(m, ElementTriP2())
    u = solve(a.assemble(basis), rhs.assemble(basis))
    errs.append(np.sqrt(float(l2err.assemble(basis, u=basis.interpolate(u)))))
    rate = f"  rate {np.log2(errs[-2] / errs[-1]):.2f}" if len(errs) > 1 else ""
    print(f"{m.nelements:6d} triangles, {basis.N:6d} dofs: L2 error {errs[-1]:.3e}{rate}")

if __name__ == "__main__":
    basis.plot(u, title="u = xy on the sphere").show()
