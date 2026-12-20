# springrep in skfemx: programmable CAD, a Workbench tab and tetrahedral meshing

Research notes on how to add programmable Python CAD based on
[springrep](https://github.com/springcraft-ai/springrep) to skfemx, give it its
own tab in the Workbench, and connect the B-rep to skfemx through a
tetrahedral mesh generator. The notes cover options at each of these three
layers, then a recommended order of work.

Everything under "Measured" was run in this session against springrep 2.5.0
from crates.io, using small throwaway Rust programs. These are not part of
the repository.

---

## 1. What springrep provides

| | |
|---|---|
| Crate | `springrep` 2.5.0 (18 Dec 2026), MIT OR Apache-2.0, safe Rust, **zero dependencies**, about 264k lines including tests |
| Modelling | primitives (block, cylinder, sphere, ellipsoid, torus, cone); planar `Profile`s; extrude, revolve, sweep along legs, helix or curve; lofts; union, difference and intersection (`union_all`, `difference_all`); fillets and chamfers (constant, variable, shaped); shell, offset, draft, face move or delete; affine maps; sheets; sewing |
| Assemblies | `boolean::imprint(parts, Glue)`: separate parts with **conformal contact faces** (the same edges on both sides) and a `Contact` list. This maps directly to multi-material subdomains. |
| History | every face carries `FaceName`s `feature.face` (`plate.end`, `bore.side`, `round.round_0`). Names follow splits and merges and never depend on geometry. `pick::faces_named`, `edges_named`. **These names become skfemx boundary tags.** |
| Queries | `rays::Rays::cast` (segment and ray crossings with the face hit), `Rays::holds` / `side` (inside, outside or on), `distance::Nearest::to(p)` (closest point), `Surface::eval/normal/project_near`, `Curve::eval/project`, `probe::thin_places`, `narrow_faces`, exact `measure` (volume, area, inertia, bbox, sections) |
| Tessellation | `mesh::tessellate(b, MeshOptions{linear, angular})` → `positions`, `triangles` and `faces: Vec<(FaceId, Range)>`. Watertight because each edge is sampled once and shared by its faces. Each face is a CDT in its parameter plane, refined for **deflection** (chordal error and normal turn), not for size. `mesh::display` / `glb_with_edges` write binary glTF with a `_FACE` id per node, plus edges with their dihedral angles. |
| Exchange | STEP AP214 read and write. The writer stores each face's names (`step/write.rs`). |
| Control | `ctx::Ctx`: cancellation and progress for slow operations |
| Threads | `threads::spread` runs work on the calling thread whenever spawning fails, and the source comments name WebAssembly without threads as the case this covers |

### Measured

* **Toolchain.** The crate pins Rust 1.99 in `rust-toolchain.toml`, but it
  builds with **1.95 and later**. Release builds take 1 min 27 s on 4 cores.
  With **Rust 1.93, the toolchain Pyodide 314.0.8 uses**, the build fails in
  three places:
  * `edit/near.rs:999`: `if let` guards
  * `edit/near.rs:1075`: `array_windows`
  * `ctx/context.rs:135`: `atomic_try_update`

  Each is a local rewrite. The choices are to carry a three-line patch, build
  the Pyodide wheel with a newer Rust (riskier, because it changes the
  Rust/Emscripten pairing), or wait for Pyodide to update its toolchain.
* **WebAssembly.** `cargo check --target wasm32-unknown-unknown` passes. A
  `cdylib` calling booleans, fillets, STEP read/write, tessellation and rays
  is **7.2 MB of wasm, 2.4 MB gzipped** (release, thin LTO). The Workbench
  currently loads 17.7 MB at startup, so the CAD code should be downloaded
  only when it is used.
* **Speed.** The README's plate with a filleted bore (8 faces) builds in about
  1 ms. `Rays::holds` takes about 2.4 µs per point natively, and on a
  9600-point grid every point it called inside or outside was right; the
  0–1 ms model and µs queries leave plenty of room for oracle-driven meshing.
* **Tessellation is a display mesh, not a meshing input.** Results for the
  same plate:

  | `linear` | triangles | time | min radius ratio | 5th percentile | below 0.1 | longest edge |
  |---|---|---|---|---|---|---|
  | 0.5 | 216 | 1.2 ms | 0.017 | 0.057 | 28 | 60.5 (whole plate side) |
  | 0.05 | 434 | 1.2 ms | 0.021 | 0.075 | 43 | 60.5 |
  | 0.005 | 3598 | 7.4 ms | 0.005 | 0.145 | 168 | 60.5 |

  Flat faces are never refined, so long slivers stay. The surface needs
  remeshing to a size field before any volume mesher can use it (§5.2).
  Surface meshers that sample the geometry directly avoid that step (§5.3).
* **Face names**, read back from the bored plate:
  `plate.start, plate.end, plate.u_min, plate.u_max, plate.v_min, plate.v_max, bore.side, round.round_0`.
  These are good tag names exactly as they are.
* **Note** that `Profile::circle(c, d)` takes a diameter.

### Project risk

There were 12 releases in 31 days (1.0.0 on 18 Nov, 2.0.0 on 20 Nov, 2.5.0
on 18 Dec 2026), and API signatures moved between them: `step::read` now
takes `&[u8]` and returns an `Import`, and `edit::shell` takes a `Wall`. The
crate ships a `CLAUDE.md`. Pin an exact version, keep the bindings thin and
in one module, and run a small test corpus of models on every upgrade.

---

## 2. Overall shape

```text
 Geometry tab (Python)            bridge (Rust)                                skfemx
 ─────────────────────   ┌─────────────────────────────────────────────┐   ──────────────────────
 skfemx.cad script  ───► │ Geometry oracle (trait)                     │   MeshTet / MeshTet2
   springrep Brep        │   inside(p), crossings(seg)->face id,       │     .boundaries
   names, imprint        │   nearest(p)->(q, face), feature curves     │       {"bore.side": facets}
   STEP in/out           │ size field  h(x)                            │     .subdomains
                         │ [surface mesh] → volume mesh → optimise     │       {"part0": tets}
                         │ tags: face id → names, solid → subdomain    │   Basis, forms, solve
                         │ P2: snap edge midpoints to exact geometry   │
                         └─────────────────────────────────────────────┘
```

Two decisions carry most of the weight:

1. **The mesher sees springrep only through a small trait.** The volume
   mesher then also works on implicit geometry (balls and boxes in tests,
   `MeshTet.init_ball` as a reference) and on STEP imports, and a springrep
   API change touches one adapter file.
2. **Tags come from names.** A boundary facet records the `FaceId` it lies on,
   and its tags are that face's names. A tet records the solid that holds it,
   and its subdomain is that part's name. In skfemx this is
   `with_boundaries({name: facets})` and `with_subdomains({name: elements})`,
   both of which exist today.

---

## 3. The Python CAD layer

### Packaging options

| | A. Inside `skfemx._core` behind a Cargo feature `cad` | B. Separate wheel `skfemx-cad` (PyO3), optional dependency | C. Workspace: `skfemx-mesh` (pure Rust, no springrep) in core and `skfemx-cad` as its own wheel |
|---|---|---|---|
| Build time and MSRV | springrep's ~1.5 min build and Rust 1.95+ requirement land on every skfemx build | kept apart | kept apart |
| Pyodide startup | +2.4 MB gzipped for everyone | loaded on demand when the Geometry tab opens or `import skfemx.cad` runs (the way `import skfem` already installs SciPy on demand) | same as B |
| Rust sharing | the mesher can use skfemx internals (`MeshTet`, refinement, `probe`) directly | only NumPy arrays cross between the wheels: `p, t` and tag index arrays. That is enough. | the mesher lives in core and can be used without CAD (implicit shapes, STL); `skfemx-cad` contributes the springrep oracle |
| Release cadence | skfemx releases whenever springrep does | independent | independent |

**Recommendation: C.** A pure-Rust `skfemx-mesh` crate holds the tet
generator and the optimisation and tag code, built against the oracle trait.
It compiles into skfemx core with no new dependencies, so
`MeshTet.from_implicit(f, h)` becomes possible on its own. `skfemx-cad` is a
small PyO3 wheel containing springrep, the springrep oracle and the Python
API. It returns `(p, t, boundaries, subdomains)` arrays, which
`skfemx.cad` wraps into `MeshTet`/`MeshTet2`. If a second wheel turns out to
be too much for the Pyodide build, fall back to A, keeping the same code
split as Cargo features.

### API design

Every springrep operation returns a new `Brep`, which maps naturally onto
immutable Python values:

```python
from skfemx.cad import *          # loads the wheel on demand in the Workbench

plate = extrude(rect(60, 40), 8, name="plate")
bore  = extrude(circle(d=12), 10, at=(0, 0, -1), name="bore")
part  = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")

part.volume, part.bbox, part.faces("bore.*")        # names, glob patterns
part.save("part.step"); Shape.load("bracket.step")

m = part.mesh(h=2.0, sizes={"bore.side": 0.4}, order=2)   # MeshTet2
m.boundaries["bore.side"], m.boundaries["plate.start"]
basis = Basis(m, ElementVector(ElementTetP2()))

asm = assembly(steel=part, rubber=gasket)            # boolean.imprint, Glue
m = asm.mesh(h=1.0)                                  # m.subdomains["steel"], ["rubber"], conformal interface
m.boundaries["steel|rubber"]                         # the contact faces
part.show()                                          # glb to the viewer
```

Design points:

* **Operators.** Use `+`, `-` and `&` for union, difference and intersection,
  plus `.fillet`, `.chamfer`, `.shell`, `.draft`, `.moved`, `.mirrored`.
  Every operation takes `name=`, because springrep's history naming depends
  on it.
* **Errors.** Map springrep's `Error` variants to Python exceptions that keep
  springrep's message.
* **Caching.** Most operations finish in milliseconds, but fillets and
  booleans on real parts take seconds. Memoise each call on its argument
  hashes in the worker, using springrep's `codec` to serialise breps, so
  re-running an edited Geometry script only recomputes what changed. This is
  a small version of skfemx's lazy-graph idea, and it makes the tab feel
  live.
* **Cancellation.** `Ctx::cancel` needs another thread to set a flag. In
  Pyodide that means a `SharedArrayBuffer`, which requires cross-origin
  isolation (COOP and COEP headers). Without isolation, the fallback is to
  terminate and restart the worker.
* **Scope.** Bind the parts users need first: profiles, sweeps, primitives,
  booleans, blends, imprint, names, STEP, measure and display. Leave
  sheets, sewing, slabs and moving solids for later.

---

## 4. The Workbench "Geometry" tab

The current layout is a single editor (`#leftPane`), a console and a viewer
(`#stage`), with Pyodide in a module worker.

* **Two editors, one interpreter.** Add tabs over the left pane: *Geometry*
  and *Analysis*. Both scripts run in the same worker and Python namespace.
  The Geometry script publishes `model` (or `cad.current`), and the Analysis
  script picks it up with `m = model.mesh(h=...)`. Running Analysis re-runs
  Geometry only when its source has changed, which the memo cache makes
  cheap.
* **Viewer.** There are two ways to show geometry:
  1. **Reuse the existing viewer first.** Turn `tessellate` output into an
     embedded `MeshTri` with 3 coordinates (skfemx already plots these),
     colour by face id, and draw feature edges from `display` as lines. This
     needs no new viewer code.
  2. **Later, add a glTF path.** Send `glb_with_edges` bytes to the main
     thread, which uses springrep's exact node normals for smooth shading and
     its creases.
* **Picking turns faces into tags.** Clicking a face shows its names and puts
  `"bore.side"` into the Analysis editor at the cursor, which makes boundary
  conditions visual. Hovering a tag in the editor highlights its faces.
* **Mesh preview.** A "Mesh" button runs `model.mesh(h)` and shows the tets
  with the existing clipping, a dihedral-angle and radius-ratio histogram,
  and the per-tag facet counts.
* **Files.** The existing upload and drop flow already writes into the Pyodide
  file system: add `.step`/`.stp` to it, mapped to `Shape.load`. Scripts that
  write STEP files show up in the downloads list as other output files do.
* **Examples.** Add the bracket, a flanged tube, a two-material imprint, and
  an end-to-end CAD → mesh → elasticity example.

---

## 5. Tetrahedral mesh generation: options

### 5.1 Shared foundation, needed by every option

| Piece | Notes and sources |
|---|---|
| Exact predicates `orient3d`, `insphere`, `orient_power` | Shewchuk 1997, *Adaptive precision floating-point arithmetic and fast robust geometric predicates* (public domain). The `robust` crate (MIT/Apache) ports orient3d and insphere. springrep's `mesh/predicates.rs` is 2D only. |
| Incremental 3D Delaunay | Bowyer 1981 and Watson 1981 cavity insertion. Insert points in BRIO or Hilbert order (Amenta, Choi, Rote 2003) and locate them with a visibility walk (Devillers, Pion, Teillaud 2002). Store tets as flat `Vec<[u32;4]>` plus a neighbour array. Use symbolic perturbation for degeneracies (Edelsbrunner and Mücke 1990; Devillers and Teillaud 2011). The weighted (regular) variant is needed for §5.3. |
| Size field `h(x)` | User global `h`; per-name `sizes={...}`; curvature (`h ≤ c·R`, from `Surface` second derivatives); thickness (`probe::thin_places`, `distance`); gradation limited by a Lipschitz bound (Borouchaki, Hecht, Frey 1997). |
| Quality and optimisation | Measures: min/max dihedral angle, radius ratio, mean ratio (Liu and Joe 1994). Moves: smart Laplacian and ODT smoothing (Chen and Xu 2004; Alliez, Cohen-Steiner, Yvinec, Desbrun 2005, *Variational tetrahedral meshing*), edge and face flips (2-3, 3-2, 4-4; Joe 1995), edge removal (Shewchuk 2002 notes), sliver exudation (Cheng, Dey, Edelsbrunner, Facello, Teng 2000), sliver perturbation (Tournois, Srinivasan, Alliez 2009), and the operation schedule of Klingner and Shewchuk 2007, *Aggressive tetrahedral mesh improvement*. |
| Tag transfer | Boundary facet → `FaceId` → names. Tet → solid holding its centroid (`Rays::holds` per part) → subdomain. |
| P2 geometry (`MeshTet2`) | Move each boundary edge's midpoint to the exact surface (`Surface::project_near`, or `Curve::project` on feature edges). Check the Jacobian at quadrature points, and if it goes negative, relax: move interior midpoints too (a linear-elasticity solve with skfemx itself, as in Persson and Peraire 2009, *Curved mesh generation and mesh refinement using Lagrangian solid mechanics*), or keep the edge straight. skfemx already has `MeshTet2`, `MeshTri2` and isoparametric P2. |
| Tests | Implicit oracles (ball, torus, box minus ball) checked against `MeshTet.init_ball` and exact volumes from `measure::volume`. Every mesh is checked for watertightness, Euler characteristic, `sum |T| = V ± O(h²)`, and tag areas against `measure` per face. |

### 5.2 Surface meshing, needed by the "surface first" generators (G3, G4)

| | Idea | Notes |
|---|---|---|
| **S1. Remesh springrep's tessellation** | Isotropic explicit remeshing (Botsch and Kobbelt 2004): split edges longer than 4/3·h, collapse edges shorter than 4/5·h, flip toward valence 6, tangential smoothing, and project each vertex back to its **own** face's exact surface. Edges between faces carrying different `FaceId`s are locked to feature curves and resampled by arc length. | Simple (about 1.5k lines) and robust on a watertight input. Face ids survive by construction. |
| **S2. Size-driven parametric meshing per face** | Mesh each face in `(u,v)` under the metric of its first fundamental form scaled by `h`, using anisotropic Delaunay refinement or frontal insertion: Borouchaki, Laug and George, *Parametric surface meshing using a combined advancing-front generalized-Delaunay approach* (2000); Bossen and Heckbert 1996; George and Borouchaki 1998, *Delaunay Triangulation and Meshing*. Discretise edges by arc length under `h` and share the samples across faces. | Higher quality and exact vertices from the start. Watch poles, seams and degenerate parametrisations, which springrep already handles in `mesh/face.rs` (pole moves, seam handling). |
| **S2'. Upstream option** | Ask the springrep maintainers to add a size criterion to `MeshOptions` (`max_edge`, or a callback `h(x)`) plus a skinny-triangle criterion on flat faces too. That would give S2 almost for free. | Costs no code here, but depends on the maintainers accepting it. Worth an issue either way. |

### 5.3 Volume generators

Each option is either a **wrapper** around an existing library or a
**clean-room** implementation written from papers.

#### G0. Wrap an existing generator (not clean room)

| Library | Licence | Pyodide | Verdict |
|---|---|---|---|
| Gmsh (via STEP: `cad.save("x.step")` → `gmsh` → `.msh` → `Mesh.load`) | GPL-2+ | no | A **CPython-only escape hatch and test oracle**, run as a separate optional install or process. skfemx already reads `.msh` physical groups. Face names travel in STEP (the writer stores them), but whether Gmsh turns them into physical groups is unverified. |
| TetGen | AGPL-3 / commercial | — | Not compatible with a BSD package. |
| CGAL Mesh_3, Constrained_triangulation_3 (CGAL 6.1, 2025) | GPL-3 / commercial | — | Not compatible. |
| Netgen | LGPL-2.1 | NGSolve runs under Pyodide / JupyterLite | Possible as a dynamically linked separate wheel, but large, C++, and an OCC-based geometry path we would bypass. |
| Geogram | BSD-3 | not packaged | Unconstrained Delaunay 3D code could be read or ported with attribution, but its constrained tetrahedralisation relies on TetGen. |
| Attene et al. CDT (2023) | GPL or LGPL | — | Not usable as code. The paper is usable (see G3). |

No generator is both permissively licensed and ready for Pyodide. That is the
case for a clean-room implementation. **Clean-room rules:** work only from the
papers, books and black-box behaviour (running Gmsh as an oracle is fine).
Never open the source of TetGen, CGAL, Gmsh, Netgen, fTetWild or Triangle.
List the sources for each module in its header, as springrep does. When
implementing with an LLM, give it the papers and our own specification, not
"do it like TetGen's `xyz`": models may have memorised copyleft code.
Permissively licensed code (Shewchuk's predicates, `robust`, `spade`,
springrep's own `cdt.rs`, Geogram) may be reused with attribution in
`LICENSES/`.

---

#### G1. Lattice-based: isosurface stuffing, then feature snapping

* **Idea.** Fill a graded body-centred-cubic lattice of tets, cut it by the
  surface through the inside/outside and crossing oracles, snap lattice
  points that lie close to the surface onto it, and warp the remainder with
  fixed stencils.
* **Sources.** Labelle and Shewchuk 2007, *Isosurface stuffing: fast
  tetrahedral meshes with good dihedral angles* (proved dihedral bounds of
  10.7°–164.8° for smooth surfaces). For multi-material: Bronson, Levine and
  Whitaker 2012 and 2014, *Lattice cleaving*.
* **Fit with springrep.** It needs only `Rays::holds`, `Rays::cast` (crossing
  parameter and face id) and `Nearest`.
* **Strengths.** Very robust (no boundary recovery, no Delaunay), fast,
  simple (about 2–4k lines), guaranteed quality, and easy to grade with an
  octree.
* **Weakness for CAD.** Sharp edges and corners are not preserved: they come
  out bevelled. A post-pass can snap nodes onto feature curves and corners,
  then repair with the §5.1 optimiser, but that pass loses the guarantees.
  Boundary facets near a feature can straddle two faces, which blurs tag
  assignment along edges.
* **Use.** The first generator that works end to end. Good for smooth and
  implicit geometry, organic shapes, `MeshTet.from_implicit`, and coarse
  previews. Not the final answer for machined parts.

#### G2. Delaunay refinement driven by geometry oracles (restricted Delaunay, protecting balls): **recommended main generator**

* **Idea.**
  1. Protect sharp feature curves and corners with weighted points
     (protecting balls).
  2. Insert points into a weighted Delaunay triangulation. A facet whose dual
     Voronoi edge crosses the surface is a surface facet; its crossing point
     is its surface centre, and the crossing reports the **face id**.
  3. Refine bad or oversize surface facets by inserting their surface
     centres, then refine bad or oversize tets by inserting their
     circumcentres. A tet belongs to the subdomain that holds its
     circumcentre.

  Surface and volume mesh come out together, with no boundary recovery.
* **Sources.**
  * Chew 1993.
  * Boissonnat and Oudot 2005, *Provably good sampling and meshing of surfaces*.
  * Oudot, Rineau and Yvinec 2005, *Meshing volumes bounded by smooth surfaces*.
  * Cheng, Dey and Ramos 2007, *Delaunay refinement for piecewise smooth complexes*.
  * Cheng, Dey and Levine 2008, and Dey and Levine 2009, *DelPSC*.
  * Rineau and Yvinec 2007, *A generic software design for Delaunay refinement meshing*.
  * Jamin, Alliez, Yvinec and Boissonnat 2015, *CGALmesh: a generic framework for Delaunay mesh generation*.
  * The book: Cheng, Dey and Shewchuk 2012, *Delaunay Mesh Generation*: its chapters on weighted Delaunay refinement and on meshing smooth surfaces and piecewise smooth complexes are the clean-room specification.
* **Fit with springrep.** Very good: the oracles it needs are exactly springrep's.

  | Oracle | springrep API |
  |---|---|
  | segment ∩ surface, with face id | `Rays::cast` |
  | which subdomain holds `p` | `Rays::holds`, per imprinted part |
  | feature curves to protect | edges whose `display` dihedral turn is above a threshold (keep every edge between faces with **different names**, so tags stay exact) |
  | edge sampling | `Curve::eval` |

* **Strengths.**
  * Sharp features are preserved.
  * Termination and topology are guaranteed for small enough protecting balls.
  * Size, curvature and thickness criteria plug straight into the refinement
    tests.
  * Multi-material conformity is natural: an interface is a surface between
    two subdomain labels, and `imprint` gives the labels.
  * Every boundary facet knows its face exactly, so tags are exact.
  * The incremental Delaunay core is shared with G3 and the optimiser.
* **Weaknesses.**
  * Needs a *weighted* Delaunay triangulation, with power predicates and
    hidden points.
  * Protecting balls around small input angles must be sized carefully: too
    big breaks topology, too small blows up the size.
  * Slivers remain after refinement, so the perturbation and exudation pass
    is mandatory.
  * Thin walls need `h` below the thickness. `probe::thin_places` helps set
    it.
  * Surface vertices lie on the surface, but facets are not flat pieces of
    the CAD faces: fine for P1, and P2 snapping closes most of the gap.
* **Effort.** About 6–10k lines of Rust, including the weighted Delaunay
  (most of the risk) and the optimiser.
* **Performance (expected, not measured).** The Delaunay core should reach hundreds of thousands of tets per second natively with
  BRIO and visibility walks. The oracle queries dominate: about 2–3 µs each
  natively, and 2–4× slower in wasm.

#### G3. Surface mesh first, then constrained Delaunay tetrahedralisation (TetGen-style)

* **Idea.**
  1. Make a size-driven surface mesh (S1 or S2).
  2. Delaunay-tetrahedralise its vertices.
  3. **Recover** the missing boundary edges and facets as a constrained
     Delaunay tetrahedralisation, adding Steiner points where needed.
  4. Remove the exterior tets and colour the subdomains by flood fill across
     the surface.
  5. Run Delaunay refinement inside (radius-edge ratio bound), then optimise.
* **Sources.**
  * Shewchuk 1998, *Tetrahedral mesh generation by Delaunay refinement*.
  * Shewchuk 2002, *Constrained Delaunay tetrahedralizations and provably
    good boundary recovery*.
  * Si and Gärtner 2005, *Meshing piecewise linear complexes by constrained
    Delaunay tetrahedralizations*.
  * Si 2015, *TetGen, a Delaunay-based quality tetrahedral mesh generator*
    (ACM TOMS), the algorithmic description and not the code.
  * Diazzi, Panozzo, Vaxman and Attene 2023, *Constrained Delaunay
    tetrahedrization: a robust and practical approach* (arXiv 2309.09805),
    for robust recovery with implicit Steiner points; the 2026 follow-up on
    surface chamfering for robust tetrahedral meshing.
  * George, Borouchaki and Saltel 2003, *"Ultimate" robustness in meshing an
    arbitrary polyhedron*.
* **Fit with springrep.** Good, once S1 or S2 exists. The surface mesh and
  its face ids are exactly the input triangles, so tags are trivial. Vertices
  can sit exactly on CAD edges.
* **Strengths.**
  * The boundary mesh is fully controlled (a fixed surface mesh in, the same
    surface mesh out), which also allows meshing STL and other triangle input.
  * It is the industry-standard pipeline.
  * Interior refinement is simple once a CDT exists.
* **Weaknesses.**
  * Boundary recovery is the hardest code in mesh generation: segment
    recovery, facet recovery, flips and Steiner points, all with exact or
    indirect predicates (Attene's approach is what made it robust).
  * Quality near the boundary is only as good as the surface mesh.
* **Effort.** About 8–15k lines on top of S1 or S2, most of the risk in
  recovery.

#### G4. Surface mesh first, then advancing front (Netgen-style)

* **Idea.**
  1. Start from the surface mesh (S1 or S2) as the initial front.
  2. Repeatedly pick the smallest front face, place an ideal point for it,
     or connect to an existing front vertex, check for intersections with a
     spatial index, and add the tet.
  3. Close the final cavities with a local Delaunay or point-insertion
     fallback.
* **Sources.**
  * Lo 1985.
  * Peraire, Peiró, Formaggia, Morgan and Zienkiewicz 1988.
  * Löhner and Parikh 1988, *Generation of three-dimensional unstructured
    grids by the advancing-front method*.
  * Schöberl 1997, *NETGEN: an advancing front 2D/3D-mesh generator based on
    abstract rules*.
  * The hybrid of Frey, Borouchaki and George 1998, *3D Delaunay mesh
    generation coupled with an advancing-front approach* (Delaunay point
    placement with a front ordering).
* **Strengths.**
  * The boundary is conforming by construction: no recovery.
  * Excellent element quality near the boundary.
  * Extends naturally to boundary layers if skfemx ever gets prisms.
* **Weaknesses.**
  * Front closure in 3D is notoriously fragile and needs a backtracking and
    fallback strategy.
  * Many tolerances.
  * Slower without careful spatial indexing.
* **Effort.** About 5–10k lines plus a fallback. The hybrid variant needs the
  §5.1 Delaunay anyway.

#### Not recommended

* **TetWild and fTetWild** (Hu et al. 2018, *Tetrahedral meshing in the
  wild*; 2020, *Fast tetrahedral meshing in the wild*). They are built for
  broken triangle soups and rely on rational arithmetic and envelopes, while
  springrep's output is already valid and watertight. Their cost and
  complexity buy nothing here, and they blur face boundaries.
* **Plain octree / marching tetrahedra.** Element quality near the boundary
  is poor. G1 covers the same ground with proven bounds.

### 5.4 Comparison

| | G0 Gmsh via STEP | G1 Stuffing | G2 Oracle Delaunay refinement | G3 Surface + CDT | G4 Advancing front |
|---|---|---|---|---|---|
| Runs in Pyodide | no | yes | yes | yes | yes |
| Licence | GPL, kept out of process | clean room | clean room | clean room | clean room |
| Sharp edges | yes | bevelled unless post-snapped | yes (protecting balls) | yes | yes |
| Quality guarantee | heuristic | proved dihedral bounds (smooth) | proved radius-edge; slivers need a pass | radius-edge; slivers need a pass | heuristic |
| Needs a separate surface mesher | no | no | **no** | yes | yes |
| Hardest part | packaging | feature snapping | weighted Delaunay, protection | boundary recovery | front closure |
| Exact face tags | maybe (names via STEP) | approximate at features | exact | exact | exact |
| Multi-material (`imprint`) | yes | yes (lattice cleaving) | natural | via flood fill | per region |
| Effort (Rust lines) | ~200 | 2–4k | 6–10k | 8–15k (+ S1/S2) | 5–10k (+ S1/S2 + fallback) |
| Reuses the shared Delaunay core | — | no | yes | yes | hybrid only |

---

## 6. Recommended order of work

1. **Bindings and the tab.** `skfemx-cad` with the core modelling API, names,
   STEP and `tessellate`/`display`. Add the Geometry tab, which renders through
   the existing `MeshTri` 3D plot, with face picking. On CPython, a
   `to_gmsh()` path gives working meshes immediately and serves as a test
   oracle. Patch the three Rust 1.95 constructs, or build with a newer
   toolchain.
2. **Shared foundation (§5.1).** Exact predicates, incremental (weighted)
   Delaunay with BRIO, quality measures, the flip, smoothing and exudation
   optimiser, tag transfer, and implicit test oracles. Benchmark against
   `MeshTet.init_ball` and exact volumes.
3. **G2 (main generator).** Start with smooth implicit and springrep solids
   that have no sharp features, then add protecting balls for feature
   curves, then multi-material through `imprint`. Exit criteria: the bracket,
   flanged tube and an imprinted two-part assembly mesh with exact tags, min
   dihedral above 10° after optimisation, and the volume error O(h²).
4. **P2 snapping into `MeshTet2`**, with the Jacobian check. This is the main
   reason to carry exact CAD into FE instead of a mesh file.
5. **Optional extras.** G1 for fast previews and implicit geometry. S1 and G3
   later, if STL input or fixed-surface-mesh workflows matter. Raise an
   upstream issue proposing a sized-tessellation option in springrep
   (S2').

Open questions for the owner:

* Is a second Pyodide wheel acceptable, or should CAD be a Cargo feature of
  the core wheel?
* Are CPython-only Gmsh paths welcome as a stopgap, or should everything stay
  Pyodide-capable from day one?
* Should the mesher accept STL and other external triangle input? That decides
  whether G3 is ever needed.
