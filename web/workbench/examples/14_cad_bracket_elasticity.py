# label: CAD → tetrahedra → elasticity, boundary conditions by face name
# %% geometry
from skfemx.cad import *

plate = extrude(rect(60, 40), 8, name="plate")
bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")

# %% analysis
# The mesh keeps the sharp edges (protecting balls) and tags every face by its
# names: the bore is clamped, the right end is pulled. Edges between faces
# are paths, e.g. m.paths["plate.end|round.round_0"]. To try element sizes
# first, run the Geometry tab, select the part and use the Mesh button.
import numpy as np
from skfemx import *
from skfemx.models.elasticity import linear_elasticity, lame_parameters

m = part.mesh(h=3.0)
print(m.mesh_report)            # quality histogram, tags and timings (also in the viewer)
e = ElementVector(ElementTetP1())
basis = Basis(m, e)
K = linear_elasticity(*lame_parameters(210e3, 0.3)).assemble(basis)
fb = FacetBasis(m, e, facets=m.boundaries["plate.u_max"])
f = LinearForm(lambda v, w: 10.0 * v[0]).assemble(fb)     # 10 N/mm² along x
u = solve(*condense(K, f, D=basis.get_dofs("bore.side")))
print("largest displacement %.4e mm" % np.abs(u).max())
