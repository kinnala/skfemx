# label: Laplace-Beltrami · PDE on a sphere (MeshTri2 in 3D)
# -Δ_Γ u + u = 7xy on the unit sphere (u = xy): curved quadratic
# triangles in 3D, tangential gradients, P2 converges at rate 3
import numpy as np

from skfemx import *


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

