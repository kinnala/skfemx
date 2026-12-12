# label: Gmsh mesh → VTU · plate with a hole (ElementVector, tags)
# Reads a Gmsh mesh with named boundaries (examples/plate_with_hole.msh,
# written by scripts/make_workbench_meshes.py), solves linear elasticity with
# vector P2 elements and writes the displacement to a VTU file.
# Upload your own .msh/.vtk/.vtu file in the Files bar and replace the
# file name below to use it.
import os
import numpy as np
from skfemx import *
from skfemx.helpers import ddot, sym_grad, trace, dot

m = Mesh.load('examples/plate_with_hole.msh')
print(f'{type(m).__name__}: {m.nvertices} vertices, {m.nelements} elements')
print('boundaries:', {k: len(v) for k, v in m.boundaries.items()})

e = ElementVector(ElementTriP2())
basis = Basis(m, e)
right = FacetBasis(m, e, facets='right')
E, nu = 1.0, 0.3
lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

@BilinearForm
def elasticity(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2 * mu * ddot(eu, ev) + lam * trace(eu) * trace(ev)

@LinearForm
def traction(v, w):
    return 0.01 * v[0]     # pull to the right

u = solve(*condense(elasticity.assemble(basis), traction.assemble(right),
                    D=basis.get_dofs('left')))
print(f'{basis.N} dofs, max |u| = {np.abs(u).max():.4e}')

# P2 displacement -> one vector per mesh vertex in the VTU file
m.save('plate.vtu', point_data={'u': (basis, u)})
print('wrote plate.vtu,', os.path.getsize('plate.vtu'), 'bytes (download it from the Files bar)')

# a plot displayed with .show() appears in the viewer, with its own options
basis.plot(u, deform=True, title='displacement (deformed)').show()
