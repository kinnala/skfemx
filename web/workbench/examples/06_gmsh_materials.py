# label: Gmsh mesh → VTU · two materials (subdomains, legacy VTK)
# Heat conduction in a block of copper and steel read from a Gmsh 2.2 file
# (examples/two_materials.msh) with physical volumes and surfaces. The
# conductivity is chosen per subdomain; the result is saved as VTU and as
# legacy VTK and read back.
import numpy as np
from skfemx import *
from skfemx.helpers import dot, grad

m = Mesh.load('examples/two_materials.msh')
print(f'{type(m).__name__}: {m.nvertices} vertices, {m.nelements} elements')
print('subdomains:', {k: len(v) for k, v in m.subdomains.items()})
print('boundaries:', {k: len(v) for k, v in m.boundaries.items()})

basis = Basis(m, ElementTetP2())
k = np.zeros(m.nelements)          # conductivity per element
k[m.subdomains['copper']] = 400.0
k[m.subdomains['steel']] = 50.0

# the copper half is x < 1: the conductivity as a function of position
@BilinearForm
def conduction(u, v, w):
    kappa = 225.0 - 175.0 * np.sign(w.x[0] - 1.0)   # 400 for x < 1, 50 for x > 1
    return kappa * dot(grad(u), grad(v))

A = conduction.assemble(basis)
T = basis.zeros()
hot = basis.get_dofs('hot')
T[hot] = 100.0
T = solve(*condense(A, x=T, D=basis.get_dofs({'hot', 'cold'})))
print(f'{basis.N} dofs, T at the interface: {T[basis.get_dofs(lambda x: np.isclose(x[0], 1.0))].mean():.2f}')

m.save('block.vtu', point_data={'T': (basis, T)}, cell_data={'kappa': [k]})
m.save('block.vtk', point_data={'T': (basis, T)}, cell_data={'kappa': [k]})
m2 = Mesh.load('block.vtu')
print('read back:', m2, 'subdomains', sorted(m2.subdomains))
material = k   # elementwise array: shows up in the viewer's Plot menu
