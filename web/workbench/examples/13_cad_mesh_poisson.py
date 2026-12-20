# label: CAD → tetrahedra → Poisson on a torus (Shape.mesh)
# %% geometry
from skfemx.cad import *

ring = torus(1.0, 0.4, name="ring")

# %% analysis
# Delaunay refinement on the exact geometry: boundary vertices lie on the
# torus, and the boundary is tagged with the face's name ("ring.tube").
from skfemx import *

m = ring.mesh(h=0.12)
print(m, m.mesh_stats)

basis = Basis(m, ElementTetP1())
A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
u = solve(*condense(A, b, D=basis.get_dofs("ring.tube")))
print("max u = %.5f" % u.max())
