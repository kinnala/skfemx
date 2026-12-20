# label: CAD → one mesh of two parts → heat conduction across an interface
# %% geometry
from skfemx.cad import *

core = sphere(0.5, name="core")
shell = sphere(1.0, name="skin") - sphere(0.5, name="hole")
asm = assembly(core=core, shell=shell)

# %% analysis
# Assembly.mesh meshes both parts at once, conformal across the contact:
# m.subdomains["core"] and ["shell"] hold each part's elements, the
# interface is m.boundaries["core|shell"], the outer face
# m.boundaries["shell/skin.skin"]. order=2 puts the edge nodes on the
# spheres (every element's Jacobian proven positive).
import numpy as np
from skfemx import *

m = asm.mesh(h=0.2, order=2)
print(m, {k: len(v) for k, v in m.subdomains.items()}, "Jacobian ratio ≥ %.2f" % m.mesh_stats["jacobian_ratio"])

basis = Basis(m, ElementTetP2())
k = np.full(m.nelements, 10.0)          # conductivity: 1 in the core, 10 in the shell
k[m.subdomains["core"]] = 1.0
kk = Basis(m, ElementTetP0()).interpolate(k)
A = BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v))).assemble(basis, k=kk)
b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
u = solve(*condense(A, b, D=basis.get_dofs("shell/skin.skin")))
# exact: u = (1 - r²)/60 in the shell, and at the centre 0.25/6 + 0.75/60
print("u at the centre: %.5f (exact %.5f)" % (u.max(), 0.25 / 6 + 0.75 / 60))
