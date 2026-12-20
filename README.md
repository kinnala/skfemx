# skfemx

A prototype of a scikit-fem-like finite element package with a Rust core
(PyO3), intended to run both in CPython and in Pyodide. It is self-contained:

* NumPy is the only runtime dependency. Assembly, sparse direct solvers, Gmsh
  and VTK mesh I/O and the sampling for plots are written in Rust.
* An interactive web viewer is included.
* A browser [Workbench](#workbench) runs everything in Pyodide.
* SciPy, scikit-fem and meshio are optional: they serve as test oracles,
  `LazyMatrix.to_scipy()` and benchmarks.

```python
from skfemx import *

m = MeshTri().refined(4)
basis = Basis(m, ElementTriP2())

@BilinearForm
def laplace(u, v, w):
    return dot(grad(u), grad(v))

@LinearForm
def rhs(v, w):
    return 1.0 * v

A = laplace.assemble(basis)                 # nothing happens yet
b = rhs.assemble(basis)                     # nothing happens yet
x = solve(*condense(A, b, D=basis.get_dofs()))   # assembly + sparse LU here
```

The script is valid scikit-fem code: replacing `skfemx` with `skfem` gives the
same numbers (see `tests/test_vs_skfem.py`).

## What is implemented

| Feature | Status |
|---|---|
| Meshes | `MeshLine` (`MeshLine1`), `MeshTri`, `MeshQuad`, `MeshTet`, `MeshHex` (`*1` aliases): default unit interval/square/cube, `(p, t)` constructor, `init_tensor`, `refined(n)`, adaptive `refined(elements or mask)` for lines, triangles and tetrahedra (scikit-fem's algorithms: the same meshes, numbered the same, for the same input; tags carried over; `curved=True` on `MeshTri2`/`MeshTet2`), `skip_boundaries`/`skip_subdomains`/`skip_paths`, `boundary_facets`, `boundary_nodes`, `interior_nodes`, `facets_satisfying`, `elements_satisfying`, `nodes_satisfying`; `edges`, `t2e`, `boundary_edges`, `edges_satisfying` (3D); `scaled`, `translated`, `morphed`, `smoothed` (lazy, sharing the topology and tags; curved meshes stay curved); `MeshTri.init_symmetric`, `MeshTri.init_lshaped`, `MeshTri.init_circle`, `MeshTri.init_sphere`, `MeshTet.init_ball` |
| Curved meshes | `MeshTri2`, `MeshQuad2`, `MeshTet2`, `MeshHex2`: quadratic (isoparametric) geometry, `from_mesh`, `init_tensor` (straight sides; scikit-fem's has no edge nodes), `MeshTri2.init_circle`/`init_sphere`, `MeshTet2.init_ball`, `refined(n)` through the linear mesh or `refined(n, curved=True)`; see [Line, curved and embedded meshes](#line-curved-and-embedded-meshes) |
| Embedded meshes | curves in 2D/3D (`MeshLine1` with 2 or 3 coordinates) and surfaces in 3D (`MeshTri`/`MeshQuad`/`MeshTri2`/`MeshQuad2` with 3 coordinates): tangential gradients, `w.t`, cell normals `w.n`, conormals on facets (scikit-fem's `MappingManifold`) |
| Tags | `with_defaults`, `with_boundaries`, `with_subdomains` (predicates, index arrays, boolean masks, oriented facets), `with_paths` (named sets of edges of 3D meshes; predicates, index arrays, oriented with `edges_satisfying(..., tangent=...)`); `m.boundaries`, `m.subdomains`, `m.paths`, `boundary_tags()`, `subdomain_tags()`; tags survive `refined()` (index sets through the child-to-parent maps of the refinement, keeping orientations) |
| Mesh files | `Mesh.load` / `Mesh.save`, `skfemx.io`: Gmsh `.msh` 2.2 and 4.1, legacy `.vtk`, `.vtu` (read and write, in Rust); see [Mesh files](#mesh-files-gmsh-vtk) |
| Plotting | `skfemx.visuals.web`: `plot`, `plot3`, `draw`, `m.draw()`, `basis.plot(x)`; see [Plotting](#plotting) |
| CAD | `skfemx.cad` on the vendored springrep B-rep kernel: profiles, `extrude`, `revolve`, `loft`, primitives, booleans (`+`, `-`, `&`), `fillet`, `chamfer`, `shell`, `offset`, `draft`, rigid and similarity maps, STEP in and out, exact measures, `assembly` (imprinted contacts), faces named by history; see [Programmable CAD](#programmable-cad-skfemxcad) |
| Elements | `ElementLineP0/P1/P2`, `ElementTriP0/P1/P2`, `ElementQuad0/1/2`, `ElementTetP0/P1/P2`, `ElementHex0/1/2`; high order: `ElementTriP3`, `ElementTriP4`, `ElementTriP(p)`, `ElementTetP(p)`, `ElementLinePp(p)`, `ElementQuadP(p)`, `ElementHexP(p)` (skfemx only); `ElementDG(e)`, `ElementLineP1DG`, `ElementTriP1DG`, `ElementQuad1DG`, `ElementHex1DG`; `ElementTriMini` (`ElementTriP1B`), `ElementTetMini`, `ElementLineMini`, `ElementTriCR`, `ElementTetCR`, `ElementTriCCR` (`ElementTriP2B`), `ElementTetCCR`, `ElementLineBubble`, `ElementTriBubble`, `ElementTetBubble`; H(div)/H(curl) at any order: `ElementTriRT(p)`, `ElementTriBDM(p)`, `ElementTetRT(p)`, `ElementTetBDM(p)`, `ElementQuadRT(p)`, `ElementHexRT(p)`, `ElementTriN(p)`, `ElementTetN(p)`, `ElementTriNedelec2(p)`, `ElementTetNedelec2(p)`, `ElementQuadN(p)`, `ElementHexN(p)`, and scikit-fem's `ElementTriRT1`/`RT2`, `ElementTriBDM1`, `ElementTriN1`/`N2`/`N3`, `ElementTetRT1`, `ElementTetN1`/`N2`, `ElementQuadRT1`, `ElementQuadN1`, `ElementHexRT1`, `ElementHexN1`/`N2` (and the `RT0`/`TetN0` aliases); see [H(div) and H(curl)](#hdiv-and-hcurl-elements) |
| Vector/mixed | `ElementVector(e)`, `ElementVector(e, dim)` (e.g. 3 components on curves and surfaces in 3D), `ElementComposite(e1, e2, ...)` and `e1 * e2` |
| Bases | `Basis`/`CellBasis` (`basis.boundary(facets)`, `probes(x)`, `interpolator(y)`), `FacetBasis` (boundary or any facet set; `w.n`; end points of 1D meshes and curves; `find`), `InteriorFacetBasis` (all interior facets by default; `side=0`/`side=1` take the traces of `f2t[0]`/`f2t[1]` at the same points, with the normal of `f2t[0]`, as in scikit-fem; `f2t` is ordered as scikit-fem's: side 0 is the element where the facet comes first in the local-facet-major order of `t2f`), `EdgeBasis` (edges of 3D meshes, e.g. along a path: `w.t`, `w.h` = edge length), `intorder=`; `b0 @ b1` (same DOFs, forms `(u1, u2, v1, v2, w)`, e.g. both sides of the interior facets) and `b0 * b1` (stacked DOFs) |
| Nonlinear | `NonlinearForm`, imported from `skfemx` and used with the ordinary helpers (scikit-fem master has it in `skfem.autodiff`): residual `form(u, v, w)` or energy `form(u, w)` with `hessian=True`; `assemble(basis, x=..., cache=True)` returns the lazy pair `(J, -F)` |
| Forms | `BilinearForm`, `LinearForm`, `Functional`; composite signatures `a(u, p, v, q, w)`; `form.assemble(basis)`, two-basis assembly `form.assemble(ubasis, vbasis)` (scikit-fem's `asm` is not provided: assemble repeated combinations of bases one by one and add the results) |
| `w` | `w.x`, `w.n`, `w.h`, `w.t` (curves and edge bases), constants, dof vectors / `basis.interpolate(x)` as fields (`w['u']`, `w.u`, `grad(w['u'])`), arrays of shape `(..., nelems, nqp)` and `QuadratureField`s, expression fields `basis.interpolate(f, **w)`; see [Working with quadrature-point data](#working-with-quadrature-point-data) |
| Quadrature points | `Field` (lazy, `.value`, `.grad`), `QuadratureField`, `basis.global_coordinates()`, `mesh_parameters()`, `dx`, `normals`, `zero_w()`, `default_parameters()`, `X`, `W`, `Functional.elemental`, `basis.project`; see [Projection](#projection) |
| Models | `skfemx.models` (`laplace`, `mass`, `unit_load`, `vector_laplace`, `linear_elasticity`, `divergence`, ...), as `skfem.models`; `laplace`, `mass`, `vector_laplace` and `linear_elasticity` have handwritten kernels on straight-sided simplices (see [Predefined forms](#predefined-forms-skfemxmodels)) |
| Helpers | `grad, d, div, curl, sym_grad, dot, ddot, mul, prod, trace, transpose, eye, identity, det, inv, cross, mag, dd`, in `skfemx.helpers` (as in scikit-fem) and at the top level (`from skfemx import *` includes them, except the alias `d`); numpy ufuncs (`np.sin`, `np.exp`, `np.sqrt`, …) inside forms |
| Linear algebra | lazy `A + B`, `c * A`, `A.T`, `A @ x`, `bmat`, `concatenate`, `condense`, `enforce`, `solve(..., solver="lu" \| "cholesky" \| "cg" \| "gmres" \| "bicgstab" \| solver_iter_pcg(...) \| solver_iter_krylov(...) \| callable)`, `build_pc_diag`, `build_pc_ilu`; eigenproblems `solve(*condense(K, M, D=D), solver=solver_eigen_sym(k=6, sigma=0.0))`, `solve_eigen`; `.to_scipy()`, `.toarray()`; `adaptive_theta` |
| Dofs | `get_dofs()`, `get_dofs(name \| {names} \| predicate \| facet indices)`, `get_dofs(elements=...)`, `get_dofs(nodes=...)`, `get_dofs(edges=...)` (3D: a path name, predicate or edge indices; the DOFs of the edges and their vertices), `skip=`, `.all(["u^1^1", ...])` (skfem dof names), `basis.split(x)`, `doflocs`, `element_dofs`, `nodal_dofs`, `edge_dofs`, `facet_dofs`, `interior_dofs` |

Reference cells (vertex, edge and facet orderings) follow scikit-fem, so `p`/`t`
arrays can be passed between the two libraries and nodal dof numbering agrees.

## Mesh files (Gmsh, VTK)

`Mesh.load(filename)` and `Mesh.save(filename, ...)` read and write meshes
with Rust code in skfemx. They need neither meshio nor scikit-fem, and they
behave the same in CPython and in Pyodide.

```python
from skfemx import *

m = Mesh.load("plate.msh")               # Gmsh 2.2 or 4.1, ASCII or binary
m.boundaries                             # {'left': facet indices, ...}
m.subdomains                             # {'plate': element indices, ...}
basis = Basis(m, ElementVector(ElementTriP2()))
...
m.save("u.vtu", point_data={"u": (basis, u)})   # DOF vectors as vertex values
m.save("u.msh", cell_data={"k": [k]})           # Gmsh 4.1 with physical groups

r = Mesh.load("u.vtu", read_data=True)   # also the fields
r.data["point_data"]["u"]                # one row per vertex
```

| Format | Read | Write |
|---|---|---|
| Gmsh `.msh` | 2.2 and 4.1, ASCII and binary (both byte orders, 4- or 8-byte sizes), `$PhysicalNames`, `$NodeData`/`$ElementData` | 4.1 (default) or 2.2 (`file_format="gmsh22"` or the `.msh2` extension), ASCII or binary |
| Legacy VTK `.vtk` | ASCII and binary, classic and 5.1 (`OFFSETS`/`CONNECTIVITY`) cell layouts, point and cell data | 4.2, ASCII or binary |
| VTK XML `.vtu` | ascii, binary (base64), appended (raw or base64), zlib-compressed, UInt32/UInt64 headers | ascii, binary, compressed (default) |

Tags:

* Gmsh physical groups become named subdomains (groups of cells) and
  boundaries (groups of facets), and in 3D meshes paths (groups of line
  elements that are mesh edges). Unnamed groups are named by their number.
  Paths are written as physical groups of line elements; they are read
  back unoriented. scikit-fem has no Gmsh encoding of paths (through
  meshio it reads only the `skfem:p:` cell data), so this is an skfemx
  extension.
* The `gmsh:physical` and `CellEntityIds` cell data of VTK files are read.
* scikit-fem's `skfem:s:`/`skfem:b:`/`skfem:p:` cell data encoding is read
  and written, so files are interchangeable with `skfem.Mesh.load`/`save`,
  including oriented boundaries (the direction of oriented paths is not
  stored, as in scikit-fem).

Data:

* `point_data` accepts vertex arrays, `(basis, x)` pairs and DOF vectors of
  P1/Q1, P2/Q2 or vector bases.
* `cell_data` takes a list with one array per cell block, as in meshio.

`Mesh.load(filename, read_data=True)` also reads the file's point and cell
data into `m.data = {'point_data': {...}, 'cell_data': {...}}`, with one row
per vertex of `m.p` and per element of `m.t`. Without the flag (the default),
the data is skipped while parsing and `m.data` is `None`. Fields that encode
tags are always read, into `m.boundaries`/`m.subdomains`/`m.paths`, and are
not part of `m.data`. `with_boundaries`, `with_subdomains`, `with_paths` and
the coordinate transforms (`scaled`, ...) keep `m.data`; `refined()` drops
it. scikit-fem's `out=` argument is not supported.

`skfemx.io.gmsh.read` and `skfemx.io.vtk.read` return everything as a plain
dict, and the two modules have per-format options.

* Line cells (Gmsh 1, VTK 3) give `MeshLine1`: a 1D mesh if all points lie on
  the x axis, otherwise a curve in 2D or 3D. Triangles and quadrilaterals
  with nonzero z coordinates give surfaces in 3D. Point cells tag the
  boundaries of line meshes.
* Quadratic cells (Gmsh triangle6, quad9, tetra10, hexahedron27; VTK 22,
  28, 24, 29) give `MeshTri2`, `MeshQuad2`, `MeshTet2`, `MeshHex2`, with
  scikit-fem's (meshio's) node orderings. They are written back as quadratic
  cells, with all nodes as points (`point_data` then has one row per node).
* Serendipity (quad8, hexahedron20) and higher-order cells are read as
  their linear corners, with a warning. Hexahedra use
scikit-fem's vertex order (`skfemx.io.HEX_MAPPING`). The reader rejects prism
and pyramid cells, and files that mix triangles and quadrilaterals.

## Plotting

`skfemx.visuals.web` is the interactive viewer of scikit-fem's
`skfem.visuals.web`. Its dependency-free `viewer.js` (WebGL2, with a canvas
fallback) ships in the package. skfemx samples the data in Rust and produces
the same `VisData.to_dict` payload as scikit-fem: tests compare the two
payloads on triangles, quadrilaterals, tetrahedra and hexahedra.

```python
from skfemx.visuals.web import plot
p = plot(basis, u, cmap="turbo")          # displays itself in Jupyter
p.save("u.html")                          # standalone HTML file
p.show()                                  # browser (or the Workbench's viewer pane)
basis.plot({"u": u, "grad u": (u, lambda w: w.grad)}, deform=True)
m.draw()                                  # the mesh
plot(*m.boundary_tags())                  # boundaries by tag (3D: facets)
```

* Higher-order fields are shown on subdivided elements (`nrefs=`).
* Composite bases are split into one field per component.
* The toolbar has fields, components, colormaps, bands, warp and deformation,
  and exact clipping in 3D.
* `skfemx.visuals.data.sample(...)` returns the sampled `VisData`, which can
  be saved as VTU (`.save`) or turned into a mesh (`.to_mesh()`).

## Programmable CAD (`skfemx.cad`)

`skfemx.cad` builds exact solids (boundary representations) with the
[springrep](https://github.com/springcraft-ai/springrep) kernel, which is
vendored in `crates/springrep` and compiled into skfemx (Cargo feature `cad`,
on by default; also in Pyodide). Every face carries the names of the
operations that made it, `"feature.face"`, and later operations pick faces
and edges by these names.

```python
from skfemx.cad import *

plate = extrude(rect(60, 40), 8, name="plate")              # faces plate.start/end/u_min/…
bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")

part.volume, part.area, part.centroid, part.inertia          # exact, from the geometry
part.names()            # ['bore.side', 'plate.end', …, 'round.round_0']
part.faces("plate.v_*") # face indices by name (fnmatch patterns)
part.save("part.step"); read_step("part.step")
part.surface()          # MeshTri in 3D; subdomains are the face names
part.show()             # coloured by face; hover shows the names
asm = assembly(steel=part, rubber=gasket)   # conformal contact faces between parts
asm.mesh(h=2.0)         # one tetrahedral mesh, a subdomain per part
```

* Profiles: `rect`, `circle`, `polygon`, `spline`, `Profile.from_segments`
  with `line` and `arc`; `outline - hole` adds holes. Planes: `XY`, `YZ`,
  `XZ`, `Plane(origin, normal, xdir)`, `.offset(d)`.
* Solids: `extrude`, `revolve`, `loft`, `box`, `cylinder`, `sphere`,
  `cone`, `torus`, `ellipsoid`; `union`, `difference`, `intersection` (also
  `+`, `-`, `&`); `fillet`, `chamfer`, `shell`, `offset`, `draft`; `moved`,
  `rotated`, `mirrored`, `scaled`.
* Angles are in degrees. Lengths are in model units; the kernel's
  tolerances suit parts from millimetres to metres in size.
* Failures raise `CadError` with the kernel's message; every result is a
  valid solid (`check()` lists the validity checker's findings).
* Results are cached on the contents of their inputs, so re-running a script
  (as the Workbench does) rebuilds only what changed. `Shape`s pickle.

### Tetrahedral meshes of shapes

`shape.mesh(h)` returns a `MeshTet` made by Delaunay refinement on the exact
geometry (`crates/delmesh`, written from the literature; see
`docs/research/springrep-g2-plan.md`). Boundary vertices lie on the faces,
and `m.boundaries` has one entry per face name:

```python
ball = sphere(1, name="ball")
m = ball.mesh(h=0.1)                      # 18 653 tets in 0.3 s; m.boundaries["ball.skin"]
basis = Basis(m, ElementTetP1())
D = basis.get_dofs("ball.skin")

m = ball.mesh(h=0.4, size=lambda x: np.where(x[0] > 0, 0.1, 0.4))   # sizes from a function

# adaptive remeshing: error indicators -> target sizes -> a new mesh
sizes = refine_sizes(m, eta, theta=0.5)   # Dörfler marking; marked elements halve
m = ball.mesh(h=0.4, size=(m, sizes))     # graded, conforming, on the exact geometry

# or nested refinement that keeps to the geometry: bisect, then snap
m = ball.snap(m.refined(marked))          # new boundary vertices onto the faces and edges
q = ball.mesh(h=0.2, order=2)             # MeshTet2, edge nodes on the exact geometry

# several parts (materials) in one conforming mesh
asm = assembly(core=sphere(0.5, name="core"), shell=sphere(1, name="skin") - sphere(0.5, name="hole"))
m = asm.mesh(h=0.2)                       # m.subdomains["core"], m.subdomains["shell"]
m.boundaries["core|shell"]                # the interface, meshed once
m.boundaries["shell/skin.skin"]           # faces as "part/name"

print(m.mesh_report)                      # dihedral-angle histogram, counts per tag, timings
m = ball.mesh(h=0.02, progress=lambda stage, n: print(stage, n))   # Ctrl-C stops it
```

* `shape.snap(mesh)` moves each boundary node of a tagged tetrahedral mesh
  to the nearest point of its face, of the CAD edge joining its two faces,
  or of the corner its faces share. Which faces is read from the face-name
  tags. A move that would invert an element is halved, then dropped.
  `smooth=k` adds guarded Laplacian smoothing of the interior. On
  `MeshTet2`, the boundary edge nodes are moved too. The ball's P2 volume
  error falls from 1.1e-1 (straight sides) to 1.5e-3, and as about h⁴.

* The volume error of the ball falls as h² (2.5e-2, 6.2e-3, 1.6e-3 for
  h = 0.2, 0.1, 0.05), and P1 solutions of Poisson's problem converge at
  the first-order rate (`tests/test_meshing.py`).
* Sharp edges and corners are kept. Every edge between faces of different
  names, and every crease, is protected by weighted points (protecting
  balls). Its mesh edges are the path `m.paths["a|b"]`, named after the two
  faces. Boundary triangles never straddle two CAD faces, so a box meshes
  with its exact volume and the plate above with every face tagged.
* Slivers are removed after refinement. Edge removal, 2-3 flips and
  smoothing (boundary vertices sliding on their faces) raise the smallest
  dihedral angle from about 1° to 30° on smooth shapes, and to 13–15° on
  parts with sharp edges, whose edge vertices stay put. The boundary
  triangulation and its tags are kept. `optimize=0` skips it;
  `m.mesh_stats["dihedral"]` is the range of dihedral angles.
* Assemblies. `assembly(...).mesh(h)` meshes every part at once, and the
  mesh conforms across the contacts. Each element lies in one part,
  `m.subdomains[part]`, and each contact face is meshed once, as the
  interface `m.boundaries["a|b"]`. Face tags are qualified by the part
  (`"shell/skin.skin"`), and `assembly.snap(mesh)` works as `shape.snap`.
  Two conductivities in series give a P1 solution exact to 1e-15. On the
  ball in a shell, the interface vertices lie on r = 0.5 to 1e-16.
* Quadratic meshes. `mesh(h, order=2)` returns a `MeshTet2` whose boundary
  edge nodes lie on the exact geometry.
  * Every element's Jacobian is proven positive. `jacobian_bounds(m)` gives
    a lower bound of each element's Jacobian determinant from its Bernstein
    coefficients (Johnen, Remacle and Geuzaine 2013), and the snap guard
    uses it.
  * Elasticity on the straight mesh carries the boundary moves into the
    interior (Persson and Peraire 2009), so fewer boundary moves need
    shortening (`snap(..., relax=True)`).
  * On the ball, the P2 L2 error of a Poisson problem falls as h^3.4 (as h²
    with straight sides). Two materials with a curved interface converge
    the same way.
* The core is a deterministic regular (weighted Delaunay) triangulation with
  exact predicates: 10⁶ points in about 5 s natively and 7 s in Pyodide,
  with the same cells in both.

## Line, curved and embedded meshes

```python
from skfemx import *

m = MeshLine(np.linspace(0, 1, 11))           # 1D: p of shape (1, N)
b = Basis(m, ElementLineP2())
fb = FacetBasis(m, ElementLineP2(), facets=m.with_defaults().boundaries["right"])

disk = MeshTri2.init_circle(3)                # quadratic geometry
basis = Basis(disk, ElementTriP2())           # isoparametric P2

sphere = MeshTri2.init_sphere(3)              # a curved surface in 3D
b = Basis(sphere, ElementTriP2())
lb = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v)  # Laplace-Beltrami

truss = MeshLine1(p3d, t)                     # bars in 3D: p of shape (3, N)
b = Basis(truss, ElementVector(ElementLineP1(), 3))
axial = BilinearForm(lambda u, v, w: dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t))
```

* **Geometric dimension.** A mesh's points may have more coordinates than its
  cells have dimensions: `m.gdim() > m.dim()` for curves in 2D/3D and
  surfaces in 3D. The Jacobian is then `gdim x tdim`; skfemx uses the
  measure `sqrt(det(J^T J))` and the pseudo-inverse `(J^T J)^-1 J^T`, so that
  `grad(u)` has `gdim` components (the tangential gradient) and `grad` of a
  vector field is `ncomp x gdim`, as scikit-fem's `MappingManifold`. In
  forms, `w.x` has `gdim` components, `w.t` is the unit tangent of curves and
  `w.n` the unit normal of the cells of curves in 2D and surfaces in 3D,
  oriented by the vertex order. On facet bases `w.n` is the outward
  conormal (tangent to the surface) on surfaces and `+-t` at the end points
  of curves. `ElementVector(e, 3)` gives three displacement components on
  curves and surfaces.
* **Quadratic meshes.** `MeshTri2(doflocs, t)` stores the linear topology
  (`p`, `t`: the vertices) and `doflocs`, all P2/Q2 nodes numbered like the
  P2/Q2 DOFs of skfemx: vertices, then edges, facets and interiors.
  skfemx numbers edges and facets in order of first appearance and
  scikit-fem lexicographically, so for the same `(p, t)` the edge nodes of
  `m.doflocs` come in a different order than scikit-fem's. Both packages
  accept `t` listing all nodes of each element in the local order (6, 9, 10
  or 27 rows, scikit-fem's external format), which is independent of the
  numbering; `Mesh.from_skfem`/`to_skfem` convert through it. Every basis on
  a quadratic mesh maps with the P2/Q2 element (per point, never the affine
  shortcut). `refined()` goes through the linear mesh as in scikit-fem, so the
  new nodes lie on straight edges; `refined(n, curved=True)` places them with
  the quadratic map instead. As in scikit-fem the default integration order
  does not depend on the geometry, so integrals over curved cells (rational
  functions) are not exact with the default order; pass `intorder=` for more
  accuracy.
* **Plotting.** The viewer has a 1D mode, draws curves and surfaces in 3D,
  and samples curved cells through their quadratic map (with up to three
  subdivisions by default).
* Examples: `examples/truss3d.py` (a space truss with member forces) and
  `examples/laplace_beltrami.py` (a surface PDE on the sphere, rate 3),
  also in the Workbench menu. Kirchhoff plates and shells need C¹ elements
  (Morley, Argyris), which are not implemented yet; membranes and
  Laplace-Beltrami problems work with the H1 elements.

## Predefined forms (`skfemx.models`)

`skfemx.models` has scikit-fem's predefined forms. On straight-sided
lines, triangles and tetrahedra (with `gdim == tdim`), `laplace`, `mass`,
`vector_laplace` and `linear_elasticity(Lambda, Mu)` (numeric parameters)
assemble with handwritten kernels (`src/model_kernels.rs`). The
physical gradients are constant multiples of the reference ones, so each
element matrix is a contraction of reference tensors computed once with the
basis' quadrature: `|det J| sum_ab (J^-1 J^-T)_ab R^ab` for the Laplacian.
This skips the geometry, physical gradients and tables at every quadrature
point. Everywhere else (quads and hexes, curved or embedded meshes, facets,
other elements) the same forms take the generic path, bit for bit. The
kernels agree with the generic path to rounding (~1e-16 relative,
`tests/test_models.py`), but not bitwise. Any other bilinear form with
constant coefficients on such cells takes the same idea in general form
(see [How it works](#how-it-works)).

Core assembly time (ms, cached pattern, `benchmarks/assembly.py --models`,
Linux x86_64, 4 logical CPUs):

| case | generic, 1 thread | kernel, 1 thread | kernel, 4 threads | cforms, 1 / 4 threads |
|---|---|---|---|---|
| Poisson P1 tet 36³ | 89.5 | 31.3 | 10.1 | 34.3 / 13.0 |
| Poisson P2 tet 17³ | 37.6 | 9.6 | 4.9 | 44.0 / 13.9 |
| linear elasticity, vector P2 tet 13³ | 73.5 | 39.6 | 17.9 | 180.2 / 78.5 |

## Working with quadrature-point data

Two public types hold values at the quadrature points of a basis, in
scikit-fem's layout `(..., nelems, nqp)` (`nelems` is the number of facets
on a `FacetBasis`):

* **`Field`**: lazy. Every `basis.interpolate(...)` returns one.
  * `basis.interpolate(x)` with a DOF vector (`field.is_dof_field`,
    `field.dofs`): values and `.grad`, like scikit-fem's `DiscreteField`; a
    tuple of fields on composite bases. It can be evaluated on any basis of
    the same mesh.
  * `basis.interpolate(f, **w)` with a callable (an skfemx extension): the
    form-language expression `f(w)`, where `w` is the object forms get
    (`w.x`, `w.h`, `w.n`, the keyword arguments). A function of the
    coordinates is `lambda w: np.sin(np.pi * w.x[0])`.
* **`QuadratureField`**: materialized values. It is an `ndarray` subclass
  tied to the quadrature of its basis (kind, mesh, items, integration
  order), with `.grad` when known. NumPy operations on it
  return plain arrays.

Both, and plain arrays of shape `(nelems, nqp)` (scalar), `(d, nelems, nqp)`
(vector) or `(d, d, nelems, nqp)` (matrix), are accepted by `assemble` and
`interpolate` as keyword arguments:

```python
x = basis.global_coordinates()                       # QuadratureField (gdim, nelems, nqp)
k = 1.0 + x[0] ** 2                                  # coefficient computed in NumPy
A = BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v))).assemble(basis, k=k)

sigma = basis.interpolate(                           # an expression Field, lazy
    lambda w: lmbda * trace(sym_grad(w.u)) * eye(1.0, 3) + 2 * mu * sym_grad(w.u),
    u=x,  # a DOF vector of `basis`, interpolated automatically
)
r = LinearForm(lambda v, w: ddot(w.sigma, sym_grad(v))).assemble(basis, sigma=sigma)  # inlined
s = np.asarray(sigma)                                # materialized, (3, 3, nelems, nqp)
```

When to use which:

* **Inlining.** An expression `Field` passed to a form on a basis with the
  same quadrature is compiled into that form's tape: it is never stored at
  the quadrature points and costs no memory. This is the default and needs
  nothing from you. It saves memory, not time: the fields inside are
  interpolated again by every form that consumes the expression
  (`benchmarks/quadrature.py`, vector P2 tets, 10k elements: residual with
  the stress inlined 10 ms, with the stress materialized once 5 ms, to
  materialize it 6 ms).
* **Materializing.** `.value`, `np.asarray(field)`, NumPy arithmetic and
  history updates evaluate the expression with the compiled Rust tape
  (threaded over elements like assembly) into a `QuadratureField`. Do this
  for history variables, for data reused in many forms, or to post-process
  in NumPy. A materialized array passed to a form is read in place.
* **Plain arrays** are for data computed in NumPy (history variables,
  material models written in NumPy). They are checked by shape only;
  `QuadratureField`s and expression fields are checked against the
  quadrature of the basis being assembled ("quadrature data was created on
  a different quadrature (...) than the basis being assembled (...)").

Rules:

* A 1D array (or list, or lazy vector) of length `N` of the basis is a DOF
  vector and is interpolated on that basis (`u=x` means
  `u=basis.interpolate(x)`); otherwise a 1D array of at most 9 entries is a
  constant vector; anything else is an error naming the length and `N`
  (pass `other_basis.interpolate(y)` for a DOF vector of another basis).
  On meshes with fewer than 10 DOFs, length `N` wins.
* Arrays are copied when `assemble`/`interpolate` is called, so lazy results
  never see later in-place updates (`x += dx`). Materialized results are
  read-only and are passed without a copy; `.copy()` them to modify.
* `.grad` of an expression `Field` is not available (it would need second
  derivatives of the fields inside): write `grad()` inside the expression or
  project first. `.hess` is not available for any field yet.
* `Functional.elemental(basis, **w)` integrates per element (shape
  `(nelems,)`), from the same pointwise evaluation.
* Memory: the data are `float64`. A P2 tetrahedral mesh with 1M elements
  and 14 points per element takes 112 MB per scalar, 1 GB for a symmetric
  3x3 tensor stored in full and 9 GB for a fourth-order tangent
  (3, 3, 3, 3, nelems, nqp). Prefer inlined expression fields for large
  tensors that are only consumed by forms.

`examples/elastoplasticity.py` (also in the Workbench) is small-strain J2
plasticity with linear isotropic hardening: plastic strain and hardening
variables stored at quadrature points, the radial return map written once as
form-language expressions (the stress inlined into the residual, the history
update materialized), the consistent tangent passed to the Jacobian as
`(3, 3, 3, 3, nelems, nqp)` data, Newton in load steps. The force-displacement
curve matches the uniaxial solution to 1e-11, and the same loop runs with
the return map in NumPy.

### Projection

`basis.project(f)` is scikit-fem's L2 projection. `f` is a number, a
callable of the coordinates `x` (scikit-fem's convention; compiled when the
form language can express it, otherwise evaluated in NumPy on
`global_coordinates()`), a `Field` (a DOF field of any basis on the mesh, so
P2 -> P1 works, or an expression, compiled into the right-hand side), a
`QuadratureField` or quadrature-shaped array, or a tuple of these for
composite bases. Data given on another quadrature of the same mesh and
items is integrated on that quadrature.

The mass matrix is assembled with `cache=True` and its Cholesky
factorization is kept on the basis (per set of free DOFs: `FacetBasis`
projects onto the facet DOFs, `elements=` onto the DOFs of those elements):
repeated
projections cost one right-hand-side assembly and two triangular solves.
scikit-fem's deprecated `skfem.projection` is not provided.

### Elements

The Lagrange elements up to degree 2 are evaluated in closed form (their
matrices are unchanged). Every other element is a generic definition
(`src/elemdef.rs`): its basis functions are coefficients in an orthonormal
polynomial set of the cell (`src/polyset.rs`: Legendre products on lines,
quads and hexes, Dubiner polynomials on triangles and tetrahedra, values,
gradients and Hessians by three-term recurrences on second-order jets),
obtained

* from the dual matrix of the DOFs: the nodal `ElementTriP3`/`P4` (scikit-fem's
  nodes and node order), `ElementTriCR`, `ElementTetCR`, `ElementTetCCR`;
* or by projecting scikit-fem's explicit basis functions with exact
  quadrature: the hierarchical `ElementTriP(p)`, `ElementTetP(p)`,
  `ElementLinePp(p)`, `ElementQuadP(p)` (scaled integrated Legendre and
  Jacobi polynomials; only the vertex DOFs are nodal, `doflocs` is NaN for
  the others, as in scikit-fem), the Mini, CCR and bubble elements.

The bases agree with scikit-fem's to rounding: mass and stiffness matrices to
~1e-14 on meshes with randomly numbered vertices (every orientation of the
edges and faces), the same `doflocs`, DOF names (`'NA'` for the Mini bubble)
and default integration orders (`2 * maxdeg`; `ElementQuadP(p)` has
scikit-fem's `maxdeg = p ** 2`).

**Orientation.** The DOFs of an edge or face that depend on the order of its
vertices (point values along an edge, moments against Legendre polynomials,
the face functions of `ElementTetP`) are oriented as in scikit-fem's
`element_transforms`: per element, the functions of such an entity are
combined by a matrix `T` of the entity's orientation (a permutation for the
nodal P3/P4 edges, signs for the hierarchical edges, general matrices for
the faces of `ElementTetP` and `ElementHexP`), computed once from the DOF
functionals. skfemx applies `T` to element matrices, element vectors and the
coefficients of interpolated fields, so the tabulated reference tables stay
shared by all elements; elements without such DOFs (all of P0-P2/Q0-Q2,
Mini, CR) pay nothing.

`ElementHexP(p)` (scikit-fem has no hexahedral analogue of `ElementQuadP`):
trilinear vertex functions, on each edge the `ElementLinePp` functions of
the parameter from its first vertex times a bilinear blending, on each face
(vertices in a cycle a, b, c, d) products `L_i(u) L_j(v)` of the parameters
from a towards b and d, in the interior `L_i(x) L_j(y) L_k(z)`; `maxdeg =
3p`. Its mass matrix is a signed permutation of the Kronecker cube of
`ElementLinePp`'s.

`ElementDG(e)` makes every DOF an interior DOF with the names and the basis
of `e` (no orientation of the entity DOFs), as in scikit-fem.

Checked (`tests/test_generic_elements.py`): agreement with scikit-fem
(matrices, load vectors, probes, interpolation in forms, boundary DOFs,
`doflocs`, DG on interior facets, vector and Taylor-Hood composite elements
with orientation), continuity of the traces across every interior facet in
random orientations (including `ElementHexP`), reproduction of P_p/Q_p,
L2 rates p + 1 of a smooth Poisson problem up to p = 8 on lines, triangles
and quads, p = 6 on tetrahedra and p = 5 on hexahedra in the test suite
(p = 8 on all cells in `benchmarks/convergence.py`), and the condition
numbers of the reference mass matrices equal to scikit-fem's.

Cost: tabulating a definition is one matrix product per quadrature table,
and element matrices are dense products of the tables, so high orders on
hexahedra are expensive (`ElementHexP(8)`: 729 functions, about 0.5 s per
element for a Laplacian at `intorder=18`; there is no sum factorization).

### H(div) and H(curl) elements

Raviart–Thomas, Brezzi–Douglas–Marini and Nédélec elements of both kinds on
triangles and tetrahedra, and the tensor-product RTCF (`ElementQuadRT`,
`ElementHexRT`) and NCE (`ElementQuadN`, `ElementHexN`) families on
quadrilaterals and hexahedra, at any order (`p = 1` is the lowest, as
scikit-fem's `ElementTriRT(p)`). Forms receive vector-valued functions
with `div` (H(div)) or `curl` (H(curl)):

```python
b = Basis(m, ElementTriRT(2) * ElementDG(ElementTriP(1)))     # mixed Poisson
a = BilinearForm(lambda s, u, t, v, w: dot(s, t) + u * div(t) + div(s) * v)
b = Basis(m, ElementTetN(2))                                  # Maxwell
a = BilinearForm(lambda u, v, w: dot(curl(u), curl(v)) + dot(u, v))
```

* **Definitions (`src/vecdef.rs`).** As the scalar elements, the basis is
  the dual basis of the DOFs in the orthonormal polynomial set (one block per
  vector component): moments of the normal (H(div)) or tangential (H(curl))
  component against Legendre/Dubiner polynomials on the edges and facets,
  vector-valued moments in the interior. The conventions are scikit-fem's
  (`edge_moments`, `face_tangential_moments`, `ElementDOFs`): unnormalized
  tangents and normals from the vertex order, unnormalized test
  polynomials, the entity measure normalized. With the same DOFs the bases
  are the same, so `ElementTriRT(p)`, `ElementTriBDM(p)`, `ElementTetN2` and
  `ElementHexN2` agree with scikit-fem's to rounding;
  scikit-fem's explicit `ElementTriRT2`, `ElementTriBDM1`, `ElementTriN2`,
  `ElementTriN3` are its formulas projected, and `ElementTriN1`,
  `ElementTetRT1`, `ElementQuadN1`, `ElementHexRT1` carry scikit-fem's sign
  of the DOFs (the negative of the dual basis of the families). DOF vectors
  are interchangeable with scikit-fem's for every class scikit-fem has.
* **Orientation.** The DOFs of an edge or facet use its vertices ordered by
  their global indices (the entity transformations of the generic elements:
  signs at the lowest orders, permutations and general matrices for the
  higher-order face moments of tetrahedra and hexahedra).
* **Piola maps (`src/geometry.rs`).** Contravariant `J phi / det J` with
  `div phi = div_ref phi / det J` (signed `det J`, as scikit-fem), covariant
  `J^-T phi` with `curl phi = J curl_ref phi / det J` (3D) or
  `curl_ref phi / det J` (2D), on every cell, curved quadrilaterals and
  hexahedra included. `grad` of such a field is available on affine cells.
  Composite elements mix them with the H1 and DG elements; traces on facet
  bases (`dot(u, w.n)`), interpolated fields, probes, sampling and
  `project` work as for the other elements.
* **Checked** (`tests/test_hdiv_hcurl.py`): mass and div–div/curl–curl
  matrices equal to scikit-fem's to ~1e-14 for all 18 of its H(div)/H(curl)
  classes (distorted quadrilaterals and hexahedra too), facet traces, the
  RT1 x P0 mixed matrix, probes, projections, boundary DOFs; continuity of
  the normal or tangential component across every interior facet for all
  families up to p = 3 in random orientations; the de Rham sequence (grad
  P_k in N1_k, curl N1_k in RT_k or P_{k-1}, div RT_k = P_{k-1}) exactly;
  L2 rates k for mixed Poisson (RT_k x discontinuous P_{k-1}) and Maxwell
  (first-kind Nédélec) up to k = 4 on all cells. ex33, ex37 and ex46 run
  apart from their `asm(...)` calls and the eigensolver's new name.

### Differences from scikit-fem

* `Field` is lazy and is not an `ndarray` (scikit-fem's `DiscreteField` is):
  NumPy functions and arithmetic work on it and return arrays, `.value` and
  `np.asarray(field)` give the array, but `isinstance(f, np.ndarray)` is
  false and array methods (`f.reshape`) need `f.value` first.
* `basis.interpolate` also accepts a callable `f(w)` (expression fields).
* Same-basis DOF vectors passed to `interpolate(f, **w)` are interpolated
  automatically, as `assemble` does.
* `QuadratureField` has no `.value` (deprecated for `DiscreteField` in
  scikit-fem master); `Field.value` materializes a lazy field. Materialized
  arrays are read-only.

## Workbench

`web/workbench/` is a browser IDE for skfemx: a Python editor, an output
console and the viewer. Scripts run in Pyodide inside a module Web Worker
(Pyodide 314 runs only in module workers).

```bash
bash scripts/build_wasm.sh                  # the Pyodide wheel, in dist-wasm/
python web/workbench/build.py               # dist-web/workbench/{index.html, wheels.json}
python -m skfemx.workbench                  # serve it and open the browser
```

* At startup only Pyodide, NumPy and the skfemx wheel are downloaded:
  21.5 MB, measured in Chromium with `web/workbench/e2e.mjs` (17.7 MB before
  the CAD kernel was linked in). The previous version (`skfemx-demo`) also
  loaded SciPy, scikit-fem and meshio for the viewer and mesh I/O, about
  33.5 MB.
* Mesh files can be uploaded or dropped on the page and read with
  `Mesh.load`. Files that scripts write are listed for download.
* Examples include two that read bundled Gmsh meshes and write VTU and VTK.
* **Geometry and Analysis tabs.** The Geometry tab holds a CAD script
  (`skfemx.cad`); Run there executes it alone and shows the shapes it
  leaves, coloured by face. From the Analysis tab, Run executes the Geometry
  script first, then the Analysis script, in one namespace. Clicking a face
  inserts its name at the cursor. A script with `# %% geometry` and
  `# %% analysis` lines (as the CAD examples have) fills both tabs when
  opened; as a file it runs unchanged. STEP files can be uploaded and read
  with `read_step`.
* **Meshing in the page.** With a shape or assembly selected, the viewer
  bar offers an element size, the order and a Mesh button. The mesh is
  shown cut open and coloured by element quality, next to a report panel:
  the histogram of the smallest dihedral angles, counts, tags and timings.
  The status line follows the mesher's progress. In Pyodide a mesh takes
  1.2–1.8 times as long as natively; the bracket of example 14 meshes in
  0.26 s.
* **Stop.** `python -m skfemx.workbench` serves the page cross-origin
  isolated (COOP/COEP). There, Stop interrupts the script, or the mesher,
  within about 0.1 s through Pyodide's interrupt buffer, and Python keeps
  its state. Elsewhere, for example on GitHub Pages, Stop restarts Python.
* `plot(...).show()` displays the plot in the viewer pane.
* A script that imports `skfem` installs SciPy and scikit-fem on demand.

The URL parameters `?pyodide=`, `?skfemx=`, `?skfem=` and `?src=`, the
`--no-bundle` build for hosts that serve `.whl` files (GitHub Pages), and the
end-to-end test are described in
[web/workbench/README.md](web/workbench/README.md).

## Dependencies

| | |
|---|---|
| Runtime | `numpy` |
| `pip install skfemx[test]` | `pytest` |
| `pip install skfemx[compare]` | `scipy`, `scikit-fem`, `meshio`: comparison tests, `LazyMatrix.to_scipy()`, benchmarks |
| `pip install skfemx[gmsh]` | `gmsh`, for regenerating the test fixtures and the Workbench meshes |

The tests use `pytest.importorskip` for the optional packages. With only NumPy
and pytest installed, 274 tests pass and 107 are skipped.

## Laziness

Constructing meshes, bases, forms, `form.assemble(...)`, `condense(...)`, `bmat`, sums
and products only builds a graph. `solve` evaluates it: the mesh is refined,
topology and dof numbering are built, forms are traced and compiled, matrices
are assembled in Rust and the system is factorised by skfemx's own sparse
direct solver. Every node caches
its value, so a matrix used in several solves is assembled once. Results can
also be forced explicitly with `.evaluate()`, `np.asarray(...)`, `float(...)`
(functionals) or `.to_scipy()`. Reading `basis.N` or `m.p` builds dofs/meshes
(cheap), but never assembles.

## How it works

* **Form compiler (Rust, `src/form.rs`).** A form is called once with symbolic
  arguments. The Python side records a small tensor expression tree using only
  elementwise arithmetic, `gather`, `stack`, `sum` and unary functions; all of
  `skfemx.helpers` is built from these. Rust scalarises the tree into a
  hash-consed DAG with algebraic simplification and differentiates it
  symbolically with respect to the trial/test terminals. The result is the
  coefficient of every (trial derivative, test derivative) pair. The form is
  also checked: one that is not bilinear (or linear) is rejected with a clear
  error. Coefficients, which depend only on `x`, `n`, `h` and interpolated
  fields, become a register tape evaluated over batches of quadrature points.
* **Assembly (`src/assemble.rs`, `src/partition.rs`).** The tabulated
  coefficients are grouped by (test, trial) component and contracted with
  only the basis functions each group touches, as one small matrix product
  per element and block, which is what keeps vector and mixed elements cheap.
  Element matrices are added straight into CSR storage. The elements are
  split into compact blocks by coordinate bisection; blocks assemble their
  interior elements simultaneously and their interface elements colour by
  colour, so no two threads ever write the same entry. With `cache=True`
  the pattern and the position of every element entry are kept.
* **Reference tensors on affine cells (`AffinePlan`, `src/assemble.rs`).**
  Bilinear forms whose coefficients are constants (no `w.x`, fields,
  normals or quadrature data) on straight-sided simplices with `gdim ==
  tdim`, for H1 and H(div)/H(curl) elements alike: every physical quantity
  of a basis function (value, gradient, Piola value, div, curl) is a fixed
  linear combination of reference quantities with coefficients from `J`,
  `J^-1` and `det J`, so the element matrix is `K = sum C[r, r'] R[r, r']`,
  the reference tensors `R` tabulated once per assembly, the small matrix
  `C` per element (the vector components of a Piola element share one
  contraction). Entries within the rounding error of their contraction
  (`|K_ij| <= 8 eps sum |C| |R|`, couplings that vanish by symmetry on
  structured meshes) are set to exact zeros, which the per-point path left
  as noise of ~1e-17 (17k such entries in a P2-P1 Stokes matrix on
  `MeshTri().refined(4)`); they stay in the pattern, which is structural
  (below). The results agree
  with the per-point path to rounding, not bitwise (`tests/test_bitwise.py`
  recorded them again); everything else (variable coefficients, facets,
  quads and hexes, curved meshes) keeps the per-point path. Against
  scikit-fem's compiled `CBilinearForm`, single thread, in
  `benchmarks/families.py`: P2 and higher orders, Mini, CCR, RT/BDM/Nédélec
  of order 2 and up are faster; P1 and the lowest-order RT/Nédélec on
  simplices are 1.3-3x slower (the fixed cost per element of the generic
  loop and the CSR scatter).
* **Geometry (`src/geometry.rs`).** The map from the reference cell goes
  through a geometry element: P1/Q1 on linear meshes (borrowing `p` and `t`),
  P2/Q2 on quadratic ones. Linear meshes with `gdim == tdim` keep the
  previous code path (bitwise the same results, checked against stored
  hashes in `tests/test_bitwise.py`); curved, line and embedded meshes take a
  general path with a `gdim x tdim` Jacobian and its pseudo-inverse. The
  same code serves assembly and the viewer's sampling. Reference basis data
  become physical through `push_forward` with the element's `MapKind`
  (identity for the H1 elements, the contravariant and covariant Piola maps
  for H(div) and H(curl): value, gradient, div and curl slots of
  `piola_forward`; the double contravariant map and the element transforms
  are declared for HHJ and the C¹ elements to come), the entity
  orientation matrices of the generic elements act on element matrices,
  vectors and field coefficients, and the
  full Jacobian, its signed determinant, facet orientation signs and the
  second derivatives of the map are computed on request.
* **Linear algebra (`src/sparse.rs`).** A small CSR type handles sums,
  transposes, submatrices (condensation) and block matrices; `solve` hands the
  matrix to skfemx's sparse LU or Cholesky (`src/direct/`).
* **Quadrature.** Gauss–Legendre tensor rules on quads and hexes; on
  simplices tabulated rules up to degree 5 (triangles) and 4 (tets), then
  Stroud's conical products of Gauss–Jacobi rules ((p/2 + 1)^2 and
  (p/2 + 1)^3 points for degree p, exact to degree 30 and beyond). Default
  orders follow scikit-fem (`2 * maxdeg`, with total degree on
  tensor-product elements).

## Verification

`pytest tests` (823 tests natively with SciPy, scikit-fem master and meshio;
728 in Pyodide with SciPy and scikit-fem; 504 in Pyodide with NumPy only):

* agreement with scikit-fem to ~1e-12 on identical meshes for all 8 elements,
  with and without facet terms;
* optimal L2 convergence rates (P1/Q1: 2, P2/Q2: 3) for all 8 elements, and
  p + 1 for the high-order elements (see [Elements](#elements));
* divergence theorem on facets, linear-displacement patch tests for
  `ElementVector`, Taylor–Hood Stokes via `ElementComposite` equal to the `bmat`
  formulation, Newton for a nonlinear problem with fields (quadratic
  convergence), error messages;
* mesh I/O: round trips of every format variant for all four cell types,
  Gmsh fixtures written by Gmsh itself (`tests/data/`, generated by
  `scripts/make_gmsh_fixtures.py`), scikit-fem's example meshes, and
  exchanges with meshio and scikit-fem in both directions;
* tags under refinement and conversion to and from scikit-fem; viewer
  payloads equal to scikit-fem's; the Workbench examples;
* line meshes (P1/P2 rates, point facets), quadratic meshes (rate 4 of the
  geometry error against 2, node-for-node agreement with scikit-fem's
  loader and matrices), curves and surfaces (scikit-fem's `test_manifold`,
  trusses against analytic member forces, Laplace–Beltrami eigenvalues),
  orientation codes against scikit-fem's convention;
* quadrature-point data: values, gradients, coordinates, `dx`, mesh
  parameters and facet normals equal to scikit-fem's on the same points,
  quadrature-data coefficients equal to the same coefficient in the form
  language, inlined expression fields bitwise equal to the same expression
  written in the form, projection rates, J2 plasticity against the uniaxial
  solution (`tests/test_quadrature.py`);
* results on the meshes skfemx had before are bitwise identical to that
  version (`tests/test_bitwise.py`, stored hashes).

The full suite passes for both the parallel build and the serial build
(`--no-default-features`, which is the code path Pyodide uses), and with
`RAYON_NUM_THREADS=1`.

### Threads

Native builds use rayon's global thread pool (feature `parallel`, on by
default) for assembly, mesh topology, the numeric factorizations (subtrees
of the elimination tree in parallel, large dense updates split over
threads) and the choice of fill-reducing ordering. Set
`RAYON_NUM_THREADS` to limit the threads. Small problems stay on one
thread, as do Pyodide builds, which have no threads.

Results do not depend on the number of threads: matrices, vectors, factors
and solutions are bitwise identical for any thread count and equal to the
serial build, because every sum is formed in an order fixed by the problem
alone (`tests/test_determinism.py` compares hashes across thread counts).
DOF, facet and edge numbering are the same as without threads.

Rough timings on a 2-core sandbox (assembly / solve, in seconds):

| Problem | dofs | scikit-fem + SciPy | skfemx |
|---|---|---|---|
| Tri P2, refined 7× | 66 049 | 0.13 / 0.89 | 0.10 / 0.47 |
| Hex Q2, refined 4× | 35 937 | 16.9 / 15.6 | 2.5 / 4.4 |
| Tet P2, refined 4× | 30 481 | 0.43 / 11.0 | 0.58 / 3.6 |

## Solvers

`solve(A, b, ...)` (and `solve(*condense(...))`) chooses between:

* **Direct** (default): `solver=None`/`"auto"` (Cholesky for symmetric
  matrices, LU otherwise or if Cholesky fails), `"lu"` or `"cholesky"`.
  Robust for any nonsingular matrix and fast for 2D and moderate 3D problems;
  see the next section.
* **Conjugate gradients**: `solver="cg"`, or `solver_iter_pcg(rtol=1e-8,
  atol=0.0, maxiter=None, M="diag", x0=None, verbose=False)` for settings
  (names as in scikit-fem; `M=build_pc_diag(A)`, `M=build_pc_ilu(A)` and the
  callable form `solver(scipy_matrix, b)` work too). Preconditioned CG in
  Rust, threaded over matrix rows with results identical for any number of
  threads, and without scipy. With `condense(A, b, x=x, D=D)` it starts
  from `x` on the free dofs, so Newton iterations and time stepping that
  pass the previous state get a warm start. `solver.last_info` holds the
  iteration count, the relative residual and whether it converged; not
  converging within `maxiter` (default 10 n) gives a `RuntimeWarning` and the
  last iterate, a matrix that is not symmetric positive definite a
  `ValueError`.

Use CG for large symmetric positive definite 3D problems, when memory is
tight, or when a good initial guess is at hand. Jacobi-preconditioned CG
needs many iterations on fine meshes (the count grows like 1/h), so it does
not replace the direct solver on small, 2D or ill-conditioned problems.
* **Unsymmetric and indefinite systems**: `solver="gmres"`/`"bicgstab"`, or
  `solver_iter_krylov(krylov="gmres", M=build_pc_ilu(A), rtol=..., atol=...,
  maxiter=..., restart=20)`. GMRES(m) is restarted and right-preconditioned
  (the residual it monitors is the true one; `maxiter` counts restart
  cycles, as in SciPy), BiCGStab is right-preconditioned; both run in Rust
  with the same deterministic reductions as CG. scikit-fem passes a SciPy
  function as `krylov`: `scipy.sparse.linalg.cg`, `gmres` and `bicgstab`
  run in Rust, any other (`minres`, ...) and systems given as a SciPy
  `LinearOperator` in SciPy, with skfemx's preconditioners as operators.
  Solve-time keywords override the settings: `solve(A, b,
  solver=solver_iter_krylov(...), M=...)`.
* **Preconditioners**: `build_pc_diag(A)` (the inverse diagonal of `A`; of
  the system matrix without `A`) and `build_pc_ilu(A, drop_tol=1e-4,
  fill_factor=20)`: ILUT (Saad), or ILU(0) with `drop_tol=None,
  fill_factor=None`, factored in Rust. Rows with a zero (or tiny) diagonal,
  such as the pressure block of a saddle-point system, are factored last,
  so that their pivots come from the elimination of the rows they couple
  to; remaining tiny pivots are replaced by a small multiple of their row
  (`.shifted` counts them). scikit-fem's `build_pc_ilu` calls SciPy's
  `spilu` (SuperLU's ILUTP, with a column ordering and pivoting): the
  factors differ. On convection-diffusion GMRES needs about as many
  iterations as with `spilu`; on Taylor-Hood Stokes about 2-4 times as many
  (`spilu` keeps more fill).
* **Eigenvalue problems**: `solve(*condense(K, M, D=D),
  solver=solver_eigen_sym(k=6, sigma=0.0))` returns `(L, X)`, the `k`
  eigenvalues nearest `sigma` (default `sigma=10, k=5`) in increasing order
  and the M-orthonormal eigenvectors, expanded to all DOFs. `A` symmetric,
  `M` symmetric positive definite: Lanczos in the M-inner product with thick
  restart, on `(A - sigma M)^-1 M` with `A - sigma M` factored once (or
  `M^-1 A` with `sigma=None`, `which="LM"`/`"LA"`), in Rust.
  `solver_eigen_sym` factors `A - sigma M` with Cholesky, which needs
  `sigma` below the smallest eigenvalue; for a shift inside the spectrum it
  falls back to LU (`solver.last_info["factorization"]`). `solver_eigen`
  always uses LU. Unsymmetric problems are not supported. These replace
  scikit-fem's `solver_eigen_scipy_sym` / `solver_eigen_scipy`. Each
  eigenvector's sign is fixed (its largest component positive).

Algebraic multigrid is not implemented yet.

Time to rtol = 1e-8 in ms (`benchmarks/iterative.py`, 4-core x86-64 VM, 1 / 4
threads; Cholesky one-shot includes the analysis):

| Problem | dofs | CG iterations | CG | Cholesky one-shot | Cholesky, analysis reused |
|---|---|---|---|---|---|
| Poisson P1, tetrahedra, 36³ | 39 304 | 84 | 32 / 23 | 321 / 206 | 205 / 101 |
| Poisson P1, tetrahedra, refined 6× | 206 367 | 220 | 818 / 287 | 10 302 / 5 567 | 5 529 / 1 955 |
| Poisson P2, tetrahedra, 17³ | 29 791 | 94 | 59 / 33 | 581 / 346 | 413 / 185 |
| Elasticity Q1, hexahedra, refined 4× | 10 125 | 44 | 28 / 28 | 179 / 132 | 127 / 75 |
| Poisson P1, triangles, refined 8× | 65 025 | 468 | 267 / 158 | 111 / 99 | 42 / 27 |

The iteration counts equal those of scipy's `cg` with scikit-fem's
`build_pc_diag`. For the 206k-dof problem, the Cholesky solve adds 977 MiB
to the peak memory; CG adds five work vectors (8 MB).

`enforce(A, b, x=x, D=D)` (as scikit-fem's) is the alternative to
`condense` that keeps the system's size: the rows `D` are zeroed with
`diag` on the diagonal and `b[D] = diag * x[D]`, so `solve(*enforce(...))`
returns the full solution directly. The columns are kept, so the matrix is
unsymmetric and the direct solver uses LU; `condense` keeps a symmetric
problem symmetric (Cholesky, CG).

## Sparse direct solvers

`solve(...)` defaults to `solver="auto"`. A numerically symmetric matrix is
factored by Cholesky (half the work of LU), with LU as the fallback if it is not
positive definite; unsymmetric matrices go straight to LU. `solver="lu"` and
`"cholesky"` select one of the two directly. The whole solver stack (ordering,
symbolic analysis, factorisation, dense kernels) is skfemx's own Rust code in
`src/direct/`, with METIS as the only optional external piece.

* **Analysis** (shared): symmetric structure of A + A^T, then an ordering by
  predicted work. AMD (skfemx's port of SuiteSparse AMD, `src/direct/amd.rs`) for small problems; for medium ones AMD first,
  and nested dissection only when AMD's factor is expensive (3D, saddle
  points); nested dissection for large meshes. The nested dissection uses BFS
  level-set separators on a graph where indistinguishable dofs are merged (e.g.
  the components of a vector field), and AMD guards against graphs without good
  separators. With the default `metis` cargo feature, METIS (`METIS_NodeND`
  through `metis-sys`, also compiled into the Pyodide wheel) is run on the same
  compressed graph whenever the BFS nested dissection predicts a factorization
  whose cost outweighs METIS's run time (flops > K × edges of the compressed
  graph, K = 1.25e4 in Wasm and 3.75e4 natively); the cheaper of the two is
  kept. On 3D meshes METIS needs 1.1–2.4× fewer flops, but it takes about 5× longer
  to compute than the BFS dissection, so for small one-shot solves it is skipped.
  `SKFEMX_ORDERING=amd|nd|metis` forces a choice. Then elimination tree, column counts, fundamental supernodes and
  relaxed amalgamation (CHOLMOD's thresholds). The analysis depends only on
  the pattern and is cached by pattern fingerprint, so repeated solves with the
  same pattern skip it, with or without `cache=True`.
* **Cholesky**: multifrontal and supernodal. Each front is a panel plus an update
  matrix; blocked partial factorisation; GEMM-based triangular solves and
  Schur updates.
* **LU**: multifrontal on the symmetric structure with threshold partial pivoting
  (u = 0.01) inside each front and delayed pivots passed to the parent front
  (as in MUMPS), plus iterative refinement. This handles saddle-point systems
  (Stokes) and unsymmetric problems (convection–diffusion).
* **Kernels**: packed GEMM with register-blocked microkernels: 4x4 portable
  (WebAssembly, compiled with `simd128`), 8x4 AVX2+FMA and a 16x8 AVX-512 kernel
  written with intrinsics, chosen at runtime on x86-64.

Solve times in ms (`benchmarks/solvers.py --quick`; one-shot: analysis
included and the symbolic cache cleared; repeated: analysis reused), against
SciPy's `spsolve` (SuperLU):

| Problem | dofs | Wasm LU | Wasm Cholesky | Wasm spsolve | native LU | native Cholesky | native spsolve |
|---|---|---|---|---|---|---|---|
| Stokes P2–P1, triangles | 9 027 | 80 (repeated 43) | — | 238 | 53 (26) | — | 152 |
| Stokes P2–P1, tetrahedra | 892 | 7.1 (4.5) | — | 21 | 5.2 (4.0) | — | 14 |
| Poisson P2, triangles | 16 129 | 52 (36) | 36 (18) | 167 | 37 (23) | 25 (11) | 116 |
| Poisson P2, tetrahedra | 2 695 | 28 (22) | 17 (10) | 61 | 17 (11) | 10 (4.7) | 40 |
| Elasticity Q1, hexahedra | 1 029 | 12 (8.6) | 6.9 (4.1) | 27 | 7.1 (5.0) | 4.4 (2.0) | 17 |

The LU is 2–3× faster than `spsolve` both in Pyodide and natively. Wasm
timings are from Pyodide 314 under Node 22, native ones from a 4-core x86-64 VM
with AVX-512; the solvers ran single-threaded in both (the native
factorizations are multithreaded now, see
`benchmarks/scaling.py`). The VM is noisy, so
timings vary by about 20%. `tests/test_direct.py` covers random
unsymmetric matrices, zero diagonals (delayed pivots), saddle points with a
zero block, disconnected and dense-row patterns, and singular/indefinite
detection.

## Nonlinear forms and `cache=True`

`NonlinearForm` is linearised by the same Rust compiler as the other forms: the
residual coefficients are first derivatives of the form's expression DAG with
respect to the unknown's value and gradient terminals, the Jacobian
coefficients second derivatives. It reproduces scikit-fem master's dual-number
`NonlinearForm` (ex45, ex54 and the hyperelastic energy of ex51: same iteration
counts, solutions equal to 1e-9) and is 1.2 to 2.6 times faster.

The assembled sparsity pattern is structural: the full element blocks,
explicit zeros included, with or without `cache=True`, as in scikit-fem. It
never depends on the values, so entries that vanish by symmetry or by
rounding, a coefficient that is zero somewhere, the scale of the form or the
position of the mesh do not change it (`tests/test_csr.py`). (skfemx used to
drop the positions that received only exact zeros: the stored pattern then
followed rounding noise, and a sparser pattern made the LU of Taylor-Hood
Stokes on 150k unknowns delay 136k pivots and take 75 s instead of 3.3 s.)
`assemble(..., cache=True)` (on `NonlinearForm` and `BilinearForm`) also
keeps the CSR pattern and the position of every element entry per basis
pair, and solves
of such matrices, including after `+`, scaling, `.T` and `condense` with the
same dofs, reuse the symbolic LU (or Cholesky) analysis.
`skfemx._core.solver_stats()` reports (symbolic built, symbolic reused, numeric
factorisations). scikit-fem master has no such option; the name follows the
`cache=True` of scikit-fem PR #1219, which caches the CSR conversion.

## Building

Native: `pip install .` (or `maturin develop --release`).

WebAssembly / Pyodide: `scripts/build_wasm.sh [314.0.8]` builds the PEP 783 wheel
`skfemx-…-pyemscripten_2026_0_wasm32.whl`. It reads the toolchain from
pyodide-build's cross-build environment (Python 3.14, Emscripten 5.0.3 and
**stable** Rust 1.93 for Pyodide 314.0.8), installs it and runs `pyodide build`.
Rayon is compiled out for `target_os = "emscripten"`. The script needs github.com,
storage.googleapis.com, static.rust-lang.org and PyPI.

`node scripts/pyodide_test.mjs <pyodide dist> <skfemx wheel> [scikit-fem wheel]`
runs the test suite inside Pyodide under Node, from an extracted Pyodide
release, so no CDN is needed. Only NumPy, micropip and pytest are loaded,
unless a scikit-fem wheel is given; SciPy is then loaded as well.

CI:

* `.github/workflows/tests.yml` runs pytest on Linux, macOS and Windows
  (Python 3.10 and 3.13) with only NumPy and pytest installed. It adds a
  comparison environment (SciPy, scikit-fem master, meshio), the serial build
  that Pyodide uses (`--no-default-features --features metis,cad`), and
  `cargo test`. Its `springrep` job checks that `crates/springrep` is the
  crates.io release plus `crates/springrep/patches/`, file for file
  (`scripts/vendor_springrep.py --check`), builds the kernel with Pyodide's
  Rust 1.93 and runs its unit tests and the carried integration tests.
* `.github/workflows/wheels.yml` builds:
  * native wheels on Linux, macOS and Windows;
  * the Pyodide wheel, tested with NumPy only and with scikit-fem;
  * the Workbench, built and tested end to end in headless Chromium, and
    uploaded as an artifact;
  * on manual dispatch, an optional GitHub Pages deployment (`--no-bundle`).

Wheel sizes:

| Wheel | before mesh I/O and plotting | with them | current |
|---|---|---|---|
| Pyodide (`pyemscripten_2026_0_wasm32`) | 375 049 B | 561 915 B | 466 060 B |
| Linux x86-64 (CPython 3.13) | 1 276 439 B | 1 541 834 B | 942 335 B |

With the springrep kernel (Cargo feature `cad`, on by default), measured on
Linux x86-64 for the same source tree with and without the feature:

| Wheel | without `cad` | with `cad` |
|---|---|---|
| Pyodide (`pyemscripten_2026_0_wasm32`) | 754 561 B | 2 837 251 B |
| Linux x86-64 (CPython 3.13) | 1 475 508 B | 5 009 098 B |

In Pyodide 314 under Node the larger wheel installs in about 130 ms instead
of 60 ms, and `import skfemx` takes about 450 ms with either. To build
without the kernel, turn the feature off:
`maturin build --release --no-default-features --features parallel,metis`.

## License

skfemx is a prototype without a license file of its own yet.
`skfemx/visuals/web/viewer.js` and the sampling code in
`skfemx/visuals/data.py` are adapted from scikit-fem (BSD-3-Clause); the
license text is in `LICENSES/scikit-fem-BSD-3-Clause.txt`. The AMD ordering
in `src/direct/amd.rs` is a port of the AMD module of faer 0.24 (MIT,
`LICENSES/faer-MIT.txt`), itself a port of SuiteSparse AMD by Timothy A.
Davis, Patrick R. Amestoy and Iain S. Duff (BSD-3-Clause,
`LICENSES/SuiteSparse-AMD-BSD-3-Clause.txt`). `crates/springrep` is the
springrep B-rep kernel by Springcraft, Inc. (MIT OR Apache-2.0; skfemx uses
it under MIT, `LICENSES/springrep-MIT.txt`), vendored from crates.io with the
patches listed in `crates/springrep/VENDORED.md`. All files under `LICENSES/`
are included in the wheels.

## Known limitations

* No second derivatives in forms (`dd`, `hessian`; the generic elements
  provide reference Hessians), no C¹ or matrix-valued (HHJ, Regge)
  elements (so no Kirchhoff plates or shells), no complex forms, no
  adaptive refinement of quadrilaterals and hexahedra (scikit-fem has none
  either). Geometry is P1/Q1 or P2/Q2 (no cubic meshes).
* Adaptive refinement gives scikit-fem's meshes for the same `p, t`, but
  uniform refinement numbers the new vertices differently, so a uniform
  refinement followed by adaptive ones gives the same mesh numbered
  differently. Unlike scikit-fem, adaptive refinement of line meshes keeps
  the subdomains.
* No `ElementLineHermite`, and no `MeshLine` of quadratic order (scikit-fem
  has none either). No Rannacher–Turek element. The DG meshes
  (`MeshTri1DG`, ...) are not provided.
* scikit-fem's high-order Lagrange elements are hierarchical (only the
  vertex DOFs are nodal), so there is no `nodes="gll"` option: the
  orthonormal sets keep the definitions well conditioned at high degree.
* H(div)/H(curl): no serendipity BDM / second-kind Nédélec spaces on
  quadrilaterals and hexahedra (Arnold–Awanou), no gradients of Piola
  fields on non-affine cells (`div`/`curl` are available everywhere), no
  such elements on curves and surfaces embedded in a higher dimension;
  Dirichlet data comes from `project` (L2), not from the DOF functionals.
* `b0 @ b1` assembles each pair of bases separately and adds the results
  (four passes over the facets for two sides). `b0 * b1` needs bases on the
  same mesh (no mortar coupling of two meshes).
* scikit-fem's `asm` is not provided, nor its lists of bases (`w.idx`,
  `helpers.jump`): use `form.assemble(...)` and add the assemblies of the
  combinations of bases by hand.
* `Basis.probes` locates points through a grid of element bounding boxes
  and Newton's method on the geometry map; meshes of curves and surfaces
  embedded in a higher dimension are not supported.
* Simplices use tabulated rules up to degree 5 (triangles) and 4 (tets),
  then Stroud's conical Gauss–Jacobi products, which need more points than
  optimal symmetric rules of the same degree.
* Tetrahedral `refined()` splits the inner octahedron along its shortest
  diagonal, so the meshes differ from scikit-fem's (and keep a better minimum
  quality). Pass scikit-fem's `p, t` to get identical meshes.
* Hex/quad meshes must follow scikit-fem's vertex ordering; `init_tensor`
  produces it.
* No `.grad` of expression fields and no `.hess` at quadrature points; DG
  block-diagonal projection is not implemented.
* `Mesh.smoothed()` works on linear meshes only (on quadratic meshes
  scikit-fem's version divides by zero at the non-vertex nodes). Tags given
  as predicates are evaluated before `scaled`/`translated`/`morphed`/
  `smoothed`, as in scikit-fem, and carried over as index sets.
* Mesh files:
  * Serendipity and higher than second order Gmsh/VTK cells are read as
    linear cells.
  * Meshes that mix cell types (triangles with quadrilaterals) are rejected,
    as are prisms and pyramids.
  * XDMF, Abaqus `.inp`, MED and the other meshio formats are not supported.
    Use meshio and `Mesh(p, t)`, or `Mesh.from_skfem`.
* `Basis(..., elements=...)` (a basis on a subset of elements) is not
  implemented. Use subdomain-dependent coefficients in forms, such as
  `np.sign(...)` of `w.x`.
* The Workbench needs a browser with module workers, which every current
  browser has. Some embedding pages block its file downloads.

## Roadmap

* `Basis(mesh, elem, elements=...)`.
* C¹ and matrix-valued element families (Hermite, Morley, Argyris, HHJ,
  Regge): second derivatives in forms, derivative DOFs in the definitions,
  a per-element transformation `M_e = L_e^-T` computed from the physical
  DOFs (Kirby's theory, evaluated numerically), the double Piola maps.
* Serendipity H(div)/H(curl) spaces on quadrilaterals and hexahedra
  (BDM and second-kind Nédélec analogues).
* `skfemx.io` for XDMF (light data plus HDF5 through h5py where available)
  and mixed-cell meshes.
* Streaming VTU output for very large results.
* Workbench: a file tree for outputs, and opening VTU results in the viewer.
* Algebraic multigrid preconditioning, MINRES with block-diagonal
  preconditioners for saddle-point systems, and pivoting (ILUTP) in the
  incomplete factorization.
