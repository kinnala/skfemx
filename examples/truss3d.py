"""A pin-jointed space truss: a cantilevered square tower of bays with
diagonals, loaded at its free end. Bars are line elements in 3D (MeshLine1
with a 3 x N point array) with vector P1 displacements (three components);
the axial strain is t^T (grad u) t with the unit tangent w.t.

Runs unchanged under scikit-fem (master, with MappingManifold) by replacing
``skfemx`` with ``skfem``.
"""

import numpy as np

from skfemx import Basis, BilinearForm, ElementLineP0, ElementLineP1, ElementVector, LinearForm, MeshLine1, condense, solve
from skfemx.helpers import dot, grad

nbays, a = 6, 1.0
# four corner nodes per level, levels along x
corners = np.array([[0.0, 0.0], [a, 0.0], [a, a], [0.0, a]])
p = np.array([[i * a, y, z] for i in range(nbays + 1) for (y, z) in corners]).T
bars = []
for i in range(nbays + 1):
    n = 4 * i
    bars += [(n + k, n + (k + 1) % 4) for k in range(4)]  # ring
    if i < nbays:
        bars += [(n + k, n + 4 + k) for k in range(4)]  # chords
        bars += [(n + k, n + 4 + (k + 1) % 4) for k in range(4)]  # diagonals
    bars += [(n, n + 2)]  # a diagonal across the ring
m = MeshLine1(p, np.array(bars).T)

E_A = 1.0e3  # axial stiffness EA
basis = Basis(m, ElementVector(ElementLineP1(), 3))


@BilinearForm
def truss(u, v, w):
    # axial strain t^T (grad u) t: grad u is 3 x 3 (tangential gradient)
    return E_A * dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t)


K = truss.assemble(basis)
f = np.zeros(basis.N)
tip = np.arange(4 * nbays, 4 * nbays + 4)
f[3 * tip + 2] = -1.0  # downward load at the four tip nodes (z component)
fixed = np.concatenate([3 * np.arange(4) + k for k in range(3)])  # the base level
u = solve(*condense(K, f, D=fixed))

# member forces N = EA t^T (grad u) t, one value per bar (P0 projection)
p0 = Basis(m, ElementLineP0())
N = np.asarray(LinearForm(lambda v, w: E_A * dot(dot(grad(w.u), w.t), w.t) * v).assemble(p0, u=basis.interpolate(u)))
N /= np.asarray(LinearForm(lambda v, w: 1.0 * v).assemble(p0))

uz = u[3 * tip + 2]
print(f"{m.nelements} bars, {basis.N} dofs; tip deflection {uz.mean():.5f}")
print(f"largest tension {N.max():.3f}, largest compression {N.min():.3f}")
# the support reactions balance the load
r = K @ u - f
print(f"vertical reactions {r[3 * np.arange(4) + 2].sum():.6f} (applied load {-f.sum():.1f})")

if __name__ == "__main__":
    from skfemx.visuals.web import plot
    plot(m, N, title="axial force").show()
