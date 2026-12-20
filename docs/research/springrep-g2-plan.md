# Plan: vendored springrep and a Delaunay-refinement tet mesher (G2)

This is the follow-up to [springrep-cad-meshing.md](springrep-cad-meshing.md).
The decisions it builds on are: copy springrep into this repository, offer
programmable CAD from Python and in the Workbench, and turn B-reps into
`MeshTet`/`MeshTet2` meshes with G2. G2 is a clean-room Delaunay refinement
mesher. It asks the exact geometry questions directly, protects sharp
features with weighted points (protecting balls), and gets tags from face
names.

Measurements are on springrep 2.5.0, 4 cores, Linux x86_64.

## Progress

| Milestone | Status |
|---|---|
| M0 Vendor | done: see [M0 results](#m0-results) |
| M1 CAD API and tab | done: see [M1 results](#m1-results) |
| M2 Delaunay core | done: see [M2 results](#m2-results) |
| M3 G2 on smooth domains, adaptive sizes | done: see [M3 results](#m3-results) |
| M3b Bisect and snap | done: see [M3b results](#m3b-results) |
| M4 Sharp features | done: see [M4 results](#m4-results) |
| M5 Optimisation | done: see [M5 results](#m5-results) |
| M6 Assemblies and P2 | done: see [M6 results](#m6-results) |
| M7 Workbench meshing | done: see [M7 results](#m7-results) |

### M0 results

* **Layout as planned.** `crates/springrep` is a workspace member with the
  2.5.0 sources verbatim plus `patches/0001-rust-1.93.patch` (3 sites).
  `scripts/vendor_springrep.py` writes it, and `--check` proves the copy is
  the release plus the patches, file for file. skfemx links the kernel
  under the default Cargo feature `cad`. `src/cad.rs` holds the smoke
  binding `_core.cad_smoke` and `_core.springrep_version`, tested in
  `tests/test_cad.py`.
* **Tests.** With the patch: 1373 unit tests and the 104 tests of the six
  carried integration files pass. A cold run takes 6 min 43 s in the dev
  profile (opt-level 1) and 8 min 15 s with `--release`, because the root's
  thin LTO makes the release build slower; CI uses the dev profile. The
  skfemx suite passes natively (521 passed) and in Pyodide 314.0.8 under
  Node (507 passed), with the CAD tests included in both.
* **Pyodide works.** On `wasm32-unknown-emscripten`, booleans, fillets,
  `Rays::holds` and tessellation all run on the single thread, with no
  change beyond the patch.
* **Size and startup.**
  * Pyodide wheel: 754 561 → 2 837 251 B (+2.08 MB).
  * Native Linux wheel: 1.48 → 5.01 MB. Stripping would save about 1.4 MB
    of the 11.5 MB `.so`, so it is not worth doing.
  * Install in Pyodide takes about 130 ms instead of 60 ms; `import skfemx`
    is unchanged at about 450 ms.
* **Speed.** `cad_smoke` builds the plate, fillets it, classifies 1000
  points and tessellates: 2.6 ms natively and 5.7 ms in Pyodide at
  `linear=0.05`; 7.2 ms and 16.1 ms at `linear=0.005`. That is a factor of
  about 2.2 for wasm.
* **Platform determinism.** At `linear=0.005` the tessellation has 3598
  triangles natively, on 1 CPU and on 4 alike, but 3586 in Pyodide. Thread
  count is not the cause; the platform is, most likely the math library
  (Emscripten's musl against glibc). Volumes agree to rounding.
  Consequences: tests must not compare springrep-derived meshes across
  platforms bit for bit, and G2's determinism promise is per platform
  (§3.3).
* **Left for M1.** No Python API beyond the smoke call, and the Workbench
  is unchanged.

### M1 results

* **Bindings** (`src/cad.rs`). They differ from the plan in two ways:
  * There are no `PyProfile` or `PyFrame` classes. Profiles cross as plain
    data (loops of `(kind, numbers, name)`) and planes as
    `(origin, normal, xdir)`, which keeps the Python side hashable for the
    cache.
  * One `Brep` class holds the solid. It provides names, measures, the
    checker, tessellation, edge polylines, point classification, rigid and
    similarity maps, STEP, springrep's codec (pickling) and a digest.

  Thin `cad_*` functions cover sweeps, loft, primitives, booleans, blends,
  shell, offset, draft, imprint and STEP read. Kernel errors raise
  `skfemx.cad.CadError`.
* **Python API** (`skfemx.cad`, README "Programmable CAD"):
  * Planes (`XY`, `YZ`, `XZ`) and profiles (`rect`, `circle`, `polygon`,
    `spline`, `line`/`arc` segments; `a - b` adds a hole).
  * `Shape`, with operators, `faces(pattern)`, features, placement,
    `surface()`, `plot()` and `show()`.
  * `assembly()`.
  * An LRU cache keyed on the contents of the inputs.
  * Angles are in degrees.
* **Viewer** (`viewer.js`). `meta.labels` turns a field's values into names
  in the hover readout and the info box, `meta.summary` replaces the element
  count, and `options.onpick` reports a click that does not drag.
* **Workbench.** These parts follow the plan:
  * Geometry and Analysis tabs over one editor and one namespace. Run
    executes Geometry alone in its tab, and Geometry then Analysis from
    Analysis.
  * CAD shapes and assemblies in the plot menu; the last one is shown in the
    Geometry tab.
  * Clicking a face inserts its first name, quoted, at the cursor.
  * Errors switch to their tab.
  * Cells: `# %% geometry` and `# %% analysis` lines split an opened script.
  * STEP uploads, read with `read_step`.
  * Examples `10_cad_bracket`, `11_cad_flanged_tube` and `12_cad_assembly`.
* **Tests.**
  * `tests/test_cad.py`: 26 tests. They compare volumes with closed forms
    (offset box, shell, washer, booleans, primitives, slot), check names
    after booleans, fillets and chamfers, the STEP round trip, imprint
    contacts and splits, the surface's tags and watertightness, area per
    face, the cache, pickling and errors.
  * `tests/test_workbench.py`: the CAD examples split into two tabs, and
    errors name their tab.
  * `e2e.mjs` covers the tabs, the run modes, picking and the error routing
    in headless Chromium. All of these pass natively and in Pyodide.
* **Size.** The bindings pull in more of the kernel (loft, edit, STEP
  read): the Pyodide wheel grows from 2.84 MB at M0 to 3.46 MB.
* **Not done.**
  * Draw feature edges in the viewer (`Shape.edges()` returns them).
  * Cancel long kernel operations (Stop still restarts the worker).
  * A size-aware default for `surface()`; it is display quality only.


### M2 results

`crates/delmesh` is a workspace crate with no dependencies, linked into
skfemx. It was written from the papers cited in each module.

* **`expansion`.** Shewchuk's error-free transformations (Veltkamp
  splitting, no fused multiply-add) and expansion sums, scales and
  products. Two forms: allocating ones for the raw-coordinate fallback, and
  ones on stack buffers for the fast exact stage.
* **`predicates`.** `orient3d` and the power test. Each is a
  floating-point filter, then an exact stage on translated coordinates when
  the differences are exact (grids, nearby points), then an exact
  evaluation from the raw coordinates for anything else. The power test is
  made total by perturbing the weights symbolically, ranked by
  lexicographic order (Devillers and Teillaud 2011). There is also
  `orthocenter`.
* **`hilbert`.** Skilling's Hilbert key (21 bits per axis) and BRIO rounds,
  using a fixed-seed xorshift generator.
* **`triangulation`.** Bowyer–Watson over a power-test conflict region,
  with a stochastic visibility walk and hidden points (redundant
  insertions, and vertices that a heavy point swallows). Storage is flat:
  cells, neighbours, generation stamps and a free list. New cells are
  paired across their facets by sorting. `validate()` checks mutual
  neighbours, orientations, regularity of every facet and redundancy of
  every hidden point.
* **Difference from the plan.** One enclosing tetrahedron, holding a ball
  of ten times the input's radius, instead of 8 box corners: the corners
  are co-spherical and would need the degeneracy handling being built.
  Cells near the input's hull can differ from those of the hull's own
  Delaunay triangulation; inside, they agree with scipy's (Qhull).
* **Tests.**
  * 16 Rust tests: expansions; filter against exact; translated against
    raw; perturbation antisymmetry; orthocentres; the Hilbert curve's
    continuity; random points; an 8³ lattice (fully degenerate);
    independence from insertion order on a lattice; points on a sphere;
    duplicates and hidden points; weighted protecting balls along a segment
    keeping their edges; determinism.
  * `tests/test_delaunay.py` checks:
    * empty circumspheres;
    * scipy's interior edges are ours;
    * volume equal to the enclosing tetrahedron's;
    * the 4³-cell grid filled;
    * independence from order;
    * weights, duplicates and hidden points;
    * determinism.
  * CI runs `cargo test -p delmesh` and the benchmark.
* **Speed.**

  | | native (4 cores, one used) | Pyodide 314 under Node |
  |---|---|---|
  | 10⁶ random points | 5.1 s | 7.1 s |
  | 10⁶ weighted random points | 5.0 s | — |
  | 50³ lattice (every test degenerate) | 1.9 s | 2.6 s |
  | 100³ lattice | 17.6 s | — |

  Before the stack-buffer exact stage, the 100³ lattice took 113 s. A power
  test costs about 33 ns, and point location about 1.3 µs in BRIO order.
* **Determinism across platforms.** The cells are bit-for-bit identical
  natively and in Pyodide (SHA-256 of the cell arrays, for random, weighted
  and lattice inputs). Unlike springrep, the triangulation uses no
  math-library functions, so §3.3's determinism holds for the triangulation
  on every platform. Meshes of springrep geometry can still differ, through
  the kernel's answers.
* **Binding.** `skfemx._core.regular_triangulation(points, weights=None)`
  is private, for tests and benchmarks. The mesher (M3) will use the crate
  from Rust.

### M3 results

* **`delmesh::domain`.** The `Domain` trait has five methods: `bbox`,
  `label`, `first_crossing`, `patch_near` and `seeds`, plus bisection and
  thinning helpers. Analytic `ball` and `torus` implement it for tests.
* **`delmesh::size`.** `SizeField` is the smallest of a uniform size, a
  trilinear `Grid` and a `Background` mesh (linear per tet, found through
  buckets), with a floor. `graded` limits growth along edges.
* **`delmesh::refine`.** §3.5 without features:
  * boundary facets are those whose two orthocentres have different labels,
    with the surface centre at the first crossing;
  * facet criteria are topology, size, angle and distance; cell criteria are
    radius–edge and size; both queues take the largest first and use
    generation stamps;
  * encroachment is tested on every facet of the cells in the read-only
    conflict region;
  * a manifold-repair loop runs on the extracted boundary;
  * extraction returns compacted points, outward boundary triangles with
    their patches, labels, each point's patch, and statistics (the
    refinement reasons included).

  Changes from the plan: flat cells, which have no orthocentre, count as
  outside; and the facet cache is keyed on the neighbour's identity as well
  as its generation.
* **Bugs found on the way.** These are worth knowing for M4:
  1. The cache key without the neighbour's id let a stale boundary facet
     survive. Its surface centre was an existing vertex, and angle
     refinement then ran away to 300k points.
  2. Testing encroachment only on facets interior to the conflict region
     missed most encroachments, so interior points landed next to the
     surface. A surface ball lies in the union of its two cells'
     circumballs, so every facet of a conflicting cell must be checked.
  3. NaN orthocentres of flat cells reached the crossing search.
* **skfemx.** `CadDomain`, in `src/cad.rs`, is labelled by `Rays::holds`.
  Crossings come from `Rays::cast`, which names the face hit; the nearest
  face from `measure::face_at`; seeds from the tessellation, thinned.
  `cad_mesh` exposes all criteria, a grid and a graded background.
  * `Shape.mesh(h, size=…)` returns a `MeshTet` with a boundary per face
    name.
  * `size` is a vectorised callable (sampled on a 40-cell grid) or
    `(mesh, sizes per element or vertex)`.
  * `element_sizes` is calibrated so that remeshing with a mesh's own sizes
    reproduces it: 0.87 × mean edge, measured; the first guess,
    0.61 × mean edge, refined everything at every adaptive step.
  * `refine_sizes` marks the Dörfler set, with optional coarsening.
* **Measured** (native):

  | | tets | time | volume error | min dihedral | angles < 10° |
  |---|---|---|---|---|---|
  | `MeshTet.init_ball(3)` (reference) | 4 096 | — | 2.3e-2 | 31° | 0 % |
  | ball, h = 0.2 | 2 275 | 0.08 s | 2.5e-2 | 0.4° | 0.39 % |
  | ball, h = 0.1 | 18 653 | 0.31 s | 6.2e-3 | 0.2° | 0.43 % |
  | ball, h = 0.05 | 148 986 | 1.5 s | 1.6e-3 | 0.1° | 0.38 % |
  | torus, h = 0.05 | 113 003 | 2.8 s | — | — | — |

  The implicit ball meshes about 3× faster than the springrep sphere: on
  analytic geometry the oracle dominates. Poisson P1 on the ball: the H1
  error is 0.111, 0.059 and 0.030 for h = 0.4, 0.2 and 0.1.
* **Adaptive loop.** An indicator peaked at a point gives 2.8k, then 11k,
  then 50k tets, the region near the point growing about 7× per step against
  about 4× overall.
* **Tests.**
  * delmesh: 7 tests for the domain, sizes and refinement: ball convergence
    and Euler characteristic, torus genus one, grid sizes, determinism.
  * `tests/test_meshing.py`: 8 tests covering the ball's tags and vertices
    on the sphere, the Poisson rate, the torus, a sharp-edged plate (tagged,
    rounded), callable and background sizes, Dörfler marking, the adaptive
    loop and determinism.
  * A Workbench example, CAD → tets → Poisson on a torus. It surfaced an M1
    bug, now fixed: the inspector failed when a script left both shapes and
    a mesh with fields.
* **Across platforms.** Meshes of springrep solids differ between native
  and Pyodide builds (the ball at h = 0.1: 18 653 against 18 424 tets),
  because springrep's crossings and classifications differ in the last bits
  (M0). The triangulation itself is identical everywhere (M2). Each build is
  deterministic.
* **Pyodide.** The meshing tests run in Pyodide, 37 of them with the CAD and
  Delaunay tests, in 4 s. The Workbench example passes the end-to-end test
  in Chromium.
* **Open.**
  * Slivers: minimum dihedral angles near 0°, in about 0.4 % of the angles
    under 10° (M5).
  * Sharp features (M4): edges are rounded and their facets tagged to the
    nearest face.
  * Interfaces between labels are extracted, but the manifold check
    assumes one region (done in M6: one check per label).

### M3b results

* **`Shape.snap(mesh, min_ratio=0.1, tries=6, smooth=0)`** works on any
  tetrahedral mesh whose boundaries are tagged with this shape's face names:
  `Shape.mesh` meshes, and their `refined()` or `MeshTet2.from_mesh()`
  descendants.
  * **Targets.** Each tagged facet's face is the intersection of the faces
    its names denote, and each node collects the faces of its facets. One
    face: the nearest point of the trimmed face. Two: of the CAD edges
    joining them. Three or more: the corner they share. When the names are
    ambiguous: of the faces together. Projections are exact (springrep's
    `distance::Nearest`, new Rust `cad_project`), with one `Nearest` per
    distinct target.
  * **Guard.** Each element's volume (linear) or smallest Jacobian at 11
    sample points (quadratic) must stay above `min_ratio` times the straight
    element's. Moves of nodes on failing elements are halved, then dropped.
    `snap_stats` counts the moves made, shortened and dropped.
  * **`smooth=k`.** Guarded Laplacian smoothing of the interior vertices.
    skfemx's plain `smoothed()` inverted an element of a refined cylinder
    mesh.
  * **P2.** The edge nodes of tagged facets (found with `find_edges`) move
    too. The Bernstein-bound Jacobian check stays planned for M6 (done
    there); the sampled check is not a proof.
* **Measured.**
  * Ball, refined at every third element and snapped: every boundary vertex
    has |x| = 1 to 1e-12, no element inverts, the volume gets closer (3.958
    straight, 4.007 snapped, 4.189 exact), and the coarse vertices stay put
    (nested).
  * P2 volume error of the ball:

    | h | straight | snapped |
    |---|---|---|
    | 0.4 | 1.1e-1 | 1.5e-3 |
    | 0.2 | 2.5e-2 | 7.8e-5 |

    That is about h⁴. With u = (1 - |x|²)/6 (quadratic, so only the boundary
    errs), the P2 H1 error drops more than five-fold.
  * Cylinder: rim nodes go onto the rim circles exactly. Three rounds of
    bisect and snap stay valid; the guard shortened 4 moves in the first
    round.
  * The G2 mesh's chamfer triangles across sharp rims stay, at about 1.4 %
    volume error, until M4 protects the edges.
* **Tests.** `tests/test_meshing.py` gains three: the ball after bisection
  (on the sphere, valid, nested, closer volume, tags kept), P2 order and
  the Poisson comparison, and the cylinder's rims with repeated
  bisect-snap-smooth.

### M4 results

* **Feature graph** (`Domain::corners`, `curves`, `curve_point`,
  `distance_to_patches`; `CadDomain` in `src/cad.rs`).
  * An edge between distinct faces is a feature unless the two faces carry
    the same names and meet smoothly (`measure::normal_at` agrees at 1/4,
    1/2 and 3/4 of the edge). Faces join into patches across the other
    edges, by union-find.
  * Curves are exact through an arc-length table of 256 samples and
    `Curve::eval`. Corners are the curves' end vertices.
  * `distance_to_patches` uses a `distance::Nearest` per set of excluded
    patches, cached.
  * `BoxDomain`, an analytic box with 6 patches, 12 curves and 8 corners,
    serves the Rust tests.
* **Protection** (`delmesh::protect`):
  * Spacing along each curve: the smallest of the size, half the distance
    to other features and to the faces the curve does not bound, and half
    the curvature radius. Faces meeting the curve only at its end corners
    are left out. The spacing is made 1/2-Lipschitz and pinned to the
    corners' spacing.
  * Centres are placed where ∫1/φ passes whole numbers, exactly on the
    curve. Radius: 0.55 × the larger neighbouring gap.
  * Non-neighbours must stay apart; two balls next to one corner must only
    not hold each other's centres. The spacing is halved where a pair
    fails.
* **Refinement with features:**
  * Ball centres go in first, as weighted points (`Kind::Curve`,
    `Kind::Corner`). Seeds and refinement points inside a ball are skipped.
  * Topology is patch-exact: a vertex is on its own patch, or on a
    curve or corner bounding it.
  * Surface balls use the power distance.
  * Facets touching the protection get no angle or distance criterion:
    their orthogonal ball can be arbitrarily small, and angle refinement ran
    to 2 million points against a ball.
  * A refinement point within 1e-3 h of a vertex of its cell is not
    inserted: two facets asked for one point to the last bit, and the
    resulting slivers left topology the queues could not fix.
  * After refinement, consecutive ball centres must be joined by boundary
    edges and no boundary face may keep a vertex off the boundary; if not,
    meshing restarts with the protection at 1/2, then 1/4 (no vertex removal
    needed). The last try reports `bad_topology` and Python warns.
  * Seeds inside flat faces come from short rays through the tessellation
    triangles' centroids (a flat face's triangles have no inner vertex).
* **Python.** Boundaries are per face name, a patch giving the union of its
  faces' names. Paths are `"a|b"` per curve, for the names of the faces it
  joins, as skfemx paths. `mesh_stats` gains `balls`, `in_ball`,
  `near_vertex`, `bad_topology` and `protection_scale`. New example:
  elasticity on the bracket, clamped on `bore.side` and pulled on
  `plate.u_max`.
* **Measured** (native; every face name present, no bad topology, the first
  protection scale sufficed everywhere):

  | | h | tets | time | volume error |
  |---|---|---|---|---|
  | box 2 × 1 × 0.5 | 0.15 | 1 490 | 0.04 s | 2e-16 (exact; face areas exact) |
  | plate, filleted bore | 4 | 1 850 | 0.11 s | 5.3e-4 |
  | cylinder | 0.4 / 0.2 / 0.1 | — | — | O(h²) (test) |
  | cone (apex) | 0.3 / 0.15 / 0.075 | 301 / 2 730 / 22 387 | ≤ 0.14 s | 5.3e-2 / 1.3e-2 / 3.5e-3 |
  | open box, wall 0.5 | 2 / 1 | 9 356 / 9 341 | 0.17 s | 1e-15 |
  | block with a tangent round | 0.4 / 0.2 | 962 / 4 703 | ≤ 0.07 s | 4.5e-3 / 1.8e-3 |
  | crossing cylinders (spline curve) | 0.4 / 0.2 | 2 101 / 13 609 | 0.5 / 1.4 s | 4.3e-2 / 1.0e-2 |
  | flanged tube | 6 | 6 560 | 0.63 s | 2.0e-2 |

* **Tests.**
  * Rust: protection on a box and on a thin box; the box meshed exactly
    (faces in their planes, 12 curves, exact areas).
  * Python: the box exact with paths on its edges; the plate (faces on
    their planes and cylinders, the round's edges as circles of radius 7.5
    and 6, snap after bisection); the cylinder's O(h²) with rims as paths;
    the flanged tube.
* **Open for M5.** Slivers: the flanged tube's smallest tet has volume
  3.6e-14. Optimisation (§3.7) must keep curve and corner vertices on their
  features (`point_kind`).

### M5 results

* **`delmesh::optimize`** (Klingner and Shewchuk 2007; Shewchuk 2002;
  Freitag and Ollivier-Gooch 1997). Quality is the smallest sine of the
  dihedral angles, from 3V|e| / (2 A₁A₂), negative when inverted. Passes
  repeat (8 at most) until nothing improves. In each pass:
  * every tet below the target (30° by default) tries 2-3 flips on its
    faces, then edge removal on its edges;
  * the vertices of tets still below it are smoothed.

  An operation is kept only if it raises the worst quality it touches.
  Boundary faces and the edges on them are never flipped, so the boundary
  triangulation and its tags stay. Curve and corner vertices stay put.
* **Edge removal.** The ring around an interior edge (3–7 tets) is oriented
  so that `[a, b, r_i, r_i+1]` is positive. Each ring triangle (i < j < k)
  gives the tets `[a, r_i, r_j, r_k]` and `[b, r_k, r_j, r_i]`. Dynamic
  programming over the polygon's triangulations maximises the worst of
  them. 3-2 flips are its case n = 3.
* **Smoothing.** Interior vertices try the neighbours' centroid (full, half,
  quarter) and gradient steps on the worst quality. Boundary vertices do the
  same among their boundary neighbours, projected back with the new
  `Domain::project`.
  * Implemented for: the implicit domains (Newton on f), `BoxDomain`
    (planes), and springrep (`Surface::project`, then `eval`, on each face of
    the patch, untrimmed, the nearest kept).
  * Untrimmed is enough: a vertex leaving its face would invert a tet of its
    boundary fan, which the quality check refuses.
  * The first version projected with `distance::Nearest` on the trimmed
    faces. It was exact and gave the same quality, but cost up to 5 s.
* **Suite** (native; the dihedral range as refined → optimised, and the
  meshing time without → with optimisation):

  | | tets | dihedral | time |
  |---|---|---|---|
  | ball, h = 0.1 | 17 759 | 1.0–178.5° → 30.0–145.1° | 0.32 → 0.39 s |
  | torus, h = 0.1 | 13 083 | 1.1–178.1° → 30.0–145.7° | 0.34 → 0.43 s |
  | cylinder, h = 0.15 | 7 996 | 1.1–178.1° → 29.8–144.1° | 0.07 → 0.13 s |
  | cone, h = 0.12 | 5 138 | 1.0–178.5° → 30.1–138.2° | 0.04 → 0.07 s |
  | box | 1 424 | 1.1–178.3° → 13.5–142.0° | 0.04 → 0.06 s |
  | plate, filleted bore | 3 133 | 0.6–178.2° → 14.8–147.7° | 0.11 → 0.17 s |
  | block with a round | 2 344 | 0.8–178.7° → 13.4–145.1° | 0.05 → 0.09 s |
  | open box, wall 0.5 | 8 795 | 1.0–178.2° → 14.7–157.6° | 0.17 → 0.64 s |
  | crossing cylinders | 6 639 | 0.7–178.7° → 22.0–144.8° | 0.88 → 1.16 s |
  | flanged tube | 5 581 | 0.0–180.0° → 15.1–158.0° | 0.64 → 1.04 s |

  The exit criteria (≥ 10° on the suite, ≥ 15° on smooth shapes) are met.
  On parts with sharp edges, the remaining low angles sit next to the fixed
  curve and corner vertices. Letting them slide along their curves is the
  next lever, if needed.
* **Tests.**
  * Rust: the quality of known shapes; 2-3 flips and 3-2 by edge removal on
    configurations where each is better; the ball from below 5° to above
    25° with its boundary kept; the box at ≥ 10° and still exact.
  * Python: `optimize=0` against the default on the ball; the plate at
    ≥ 10° with its faces exact.

### M6 results

* **One domain for several parts** (`CadDomain` in `src/cad.rs`, now over
  a list of springrep arenas).
  * The label of a point is 1 + the first part that holds it (`Rays::holds`
    per part). On a contact, where two parts report the boundary, it is the
    first of them.
  * Faces are numbered globally, part after part. The two faces of each
    imprint contact are one patch, the interface. Faces within a part still
    join across smooth edges between same-named faces, but only when they
    touch the same parts, so a split top face does not join its contact
    piece.
  * Edges are matched across parts. Vertices are matched by position
    (1e-7 of the bounding box diagonal), and edges by their ends and
    midpoint. A matched class of edges is one curve when it borders two
    patches or more. The rim of a contact is one curve with three patches,
    not three protected curves.
  * `first_crossing` takes the nearest hit over the parts, and
    `distance_to_patches` the nearest over per-part `Nearest`s.
* **The mesher needed one change.** The manifold check now runs per label,
  on the faces bounding that subdomain (outside faces and interfaces). The
  union is not a manifold where an interface meets the outside, since three
  faces share each rim edge.
  * Refinement already handled labels. A facet between two different
    non-zero labels is restricted, its surface centre is on the interface,
    and its vertices must lie on that patch.
  * The optimiser never flips boundary faces, interfaces included. An
    interior edge's ring is in one subdomain, and interface vertices slide
    on the interface.
* **`Assembly.mesh(h, ...)`** has the parameters of `Shape.mesh`.
  * `m.subdomains[part]` holds each part's elements.
  * `m.boundaries["part/name"]` holds faces by qualified name.
    `m.boundaries["a|b"]` is the interface, in the parts' order.
  * `Assembly.snap` projects each node with the first part whose faces it
    lies on.
* **P2** (§3.8).
  * `mesh(h, order=2)` returns `snap(MeshTet2.from_mesh(m), relax=True)`.
  * `jacobian_bounds(m)` gives, per element, the smallest Bernstein
    coefficient of the cubic det J, which is a lower bound over the element
    (Johnen, Remacle and Geuzaine 2013). It also gives the smallest value at
    the 20 lattice points: when that is ≤ 0, the element is invalid.
  * Bernstein coefficients come from the lattice values through a fixed
    20×20 matrix. The snap guard now uses the lower bound, not 11 samples.
  * Relaxation: P2 linear elasticity on the straight mesh, with the boundary
    moves as Dirichlet data, carries them into the interior (Persson and
    Peraire 2009). The guard then checks all moves together.
  * Not done: subdividing an element whose bound is inconclusive. The guard
    shortens such an element's moves instead.
* **Measured** (native).
  * Two boxes stacked, h = 0.2: 907 tets in 0.18 s. Each part's volume is
    exactly 0.5, every element lies on its side of z = 0.5, and the
    interface vertices are at z = 0.5 exactly.
  * Two conductivities in series (1 and 10), u = 0 at the bottom and 1 at
    the top: the P1 solution is exact to 1e-15.
  * Ball r = 0.5 in a shell to r = 1, with conductivities 1 and 10 and
    −∇·(k∇u) = 1. The exact solution is piecewise quadratic with continuous
    flux. Interface vertices are at r = 0.5 to 1e-16.

    | h | tets | P1 L2 error | P2 L2 error | P2 Jacobian ratio |
    |---|---|---|---|---|
    | 0.4 | 239 | 7.3e-3 | 4.7e-4 | 0.40 |
    | 0.28 | 960 | 3.9e-3 | 1.0e-4 | 0.75 |
    | 0.2 | 2 027 | 2.6e-3 | 4.2e-5 | 0.82 |

  * Ball, Poisson with u = 1 − |x|² (P2 holds u, so only the geometry
    errs):

    | h | tets | P2, straight sides | P2, `order=2` |
    |---|---|---|---|
    | 0.5 | 151 | 1.9e-1 | 5.6e-3 |
    | 0.35 | 388 | 1.2e-1 | 2.0e-3 |
    | 0.25 | 1 099 | 5.6e-2 | 5.2e-4 |
    | 0.18 | 3 039 | 2.8e-2 | 1.5e-4 |

    About h² with straight sides and h^3.4 on the sphere, which meets the
    exit criterion of O(h³).
  * Suite with `order=2`: every element has a positive lower bound.
    "Ratio" is the smallest lower bound relative to the element's straight
    value. "Shortened" counts snapped nodes whose move was shortened, out of
    all snapped nodes.

    | | tets | ratio | shortened | time |
    |---|---|---|---|---|
    | ball, h = 0.3 | 649 | 0.86 | 0 of 450 | 0.14 s |
    | torus, h = 0.15 | 3 801 | 0.76 | 0 of 2 228 | 0.58 s |
    | cylinder, h = 0.3 | 1 006 | 0.79 | 0 of 662 | 0.16 s |
    | cone, h = 0.25 | 638 | 0.83 | 0 of 570 | 0.10 s |
    | ellipsoid 1×0.6×0.3, h = 0.12 | 1 835 | 0.80 | 0 of 1 098 | 0.60 s |
    | plate, filleted bore, h = 4 | 1 770 | 0.13 | 0 of 2 116 | 0.46 s |
    | flanged tube, h = 6 | 6 123 | 0.17 | 119 of 8 156 | 2.95 s |

    Relaxation matters on the tube. Without it, 399 moves are shortened and
    the ratio is 0.10. All boundary vertices are exact. The shortened nodes
    are edge nodes on the faces of small radius against h = 6: the bolt
    holes (r = 3.3), the bore (10.5) and the root fillets (4). They are up
    to 0.87 off the surface.
* **Pyodide** (Node, the same tests pass).

  | | native | Pyodide |
  |---|---|---|
  | two layers, h = 0.2, with the imprint | 0.19 s | 0.40 s |
  | ball in a shell, h = 0.2 | 0.04 s | 0.08 s |
  | ball in a shell, P2 on top of that mesh | 0.20 s | 0.35 s |
  | ball, h = 0.3, `order=2` | 0.10 s | 0.12 s |

  The ball in a shell gives 2 027 tets natively and 2 036 in Pyodide. The
  triangulation is the same on both, but springrep's results differ in the
  last bits (libm), as in M3.
* **Tests.**
  * Rust: a ball split by the disc x = 0, with two labels and a closed
    curve without corners. Each subdomain's boundary is closed, every tet's
    centroid is on its side, the interface is flat and the circle is
    recovered.
  * Python (`tests/test_meshing.py`):
    * the layered boxes, exact;
    * the two-material sphere with P1 and P2 (rate and gap);
    * `Assembly.snap` after bisection;
    * the P2 rate on the ball;
    * `jacobian_bounds`: straight, deliberately folded, and curved
      cylinder.
* **Workbench.** The example `15_cad_two_materials.py` meshes the ball in a
  shell with `order=2` and solves the conduction problem.
### M7 results

* **Cancellation and progress** (`delmesh::refine::mesh_with`).
  * `poll(stage, vertices)` is called at each stage (protect, refine,
    optimize) and then:
    * every 1024 seed insertions;
    * every 4096 cells of the first scan;
    * every 512 refinement steps;
    * before each optimisation pass.
  * Returning false ends the meshing with `MeshError::Cancelled`.
  * `Triangulation::insert_all_with` polls the same way.
  * Polls were needed during the seeds too. The seeds of a sphere are all
    cospherical, the exact predicates' worst case: 32 270 of them, at
    h = 0.01, take 3.4 s to insert natively. With polls there, the first
    poll comes after 0.35 s and then every 0.12 s.
* **Timings.** `Stats::seconds` holds protection, refinement and
  optimisation; `Stats::attempts` counts the protection scales tried.
* **`cad_mesh(..., progress=None)`.**
  * The poll calls `Python::check_signals`. Ctrl-C stops a native mesh, and
    so does Pyodide's interrupt buffer in the browser.
  * The poll then calls `progress(stage, vertices)`. An exception raised by
    either is the one that comes out.
  * Natively, a SIGINT 3 s into a ball at h = 0.01 stops it at once with
    `KeyboardInterrupt`.
* **Python.**
  * `mesh(progress=...)` passes the callback through; the cache key leaves
    it out.
  * `m.mesh_report` (`mesh_report(m)`, a `MeshReport` dict that prints as a
    summary) holds:
    * vertices and elements;
    * the range of dihedral angles;
    * a histogram of each element's smallest dihedral angle (5° bins, 0–75°);
    * facets and elements per tag;
    * the seconds per stage, plus P2 and total;
    * the Jacobian ratio for P2.
  * `dihedral_angles(m)` gives the smallest and largest angle per element.
* **Workbench.**
  * **Mesh controls.** The viewer bar shows `h` (default: 1/15 of the
    diagonal, two digits), linear or quadratic, and a Mesh button for the
    selected shape or assembly. They stay while its meshes are shown, for
    remeshing.
  * **Meshing.** `_viz_mesh` runs `shape.mesh` in the worker. Progress is
    posted straight from Python (`js.postMessage`) to the status line, at
    most every 0.2 s.
  * **Preview.** The new mesh joins the plot menu, cut at the middle of x,
    with each element's smallest dihedral angle (and the part) as fields.
    Its view options are not carried over to other plots.
  * **Report panel.** Counts, the dihedral range, the Jacobian bound and an
    SVG histogram (under 10° red, under 20° amber), timings, and tags
    folded. It also appears for meshes a script made.
  * **Console.** It prints the report and `m = part.mesh(h=...)` for the
    Analysis script.
  * **Stop.** On a cross-origin isolated page, the worker gets a
    `SharedArrayBuffer` as Pyodide's interrupt buffer. Stop writes SIGINT
    there, and Python, the mesher included, raises `KeyboardInterrupt` and
    keeps its state. If nothing comes back within 3 s, or without
    isolation, the worker is restarted as before.
    `python -m skfemx.workbench` now sends `Cross-Origin-Opener-Policy:
    same-origin` and `Cross-Origin-Embedder-Policy: credentialless`;
    `--no-isolation` turns them off.
* **Measured.**
  * Pyodide 314.0.8 under Node, against native; "parts" are the protect,
    refine and optimise stages:

    | | Pyodide | native |
    |---|---|---|
    | ball, h = 0.1 (17.8k tets) | 0.91 s (0.00, 0.58, 0.20) | 0.52 s (0.00, 0.40, 0.10) |
    | torus, h = 0.1 (13.1k) | 0.63 s | 0.41 s |
    | bracket, h = 3 (3.1k) | 0.26 s (0.05, 0.08, 0.11) | 0.24 s |
    | its P2 step (snap, relaxation, bounds) | 0.48 s | 0.34 s |
    | flanged tube, h = 6 (5.5k / 6.1k) | 1.44 s (0.33, 0.42, 0.64) | 1.16 s |

  * In Chromium (end-to-end test), the Mesh button took 0.21 s for the
    bracket at h = 6 (0.34 s with the view) and 0.34 s at h = 8 with P2.
  * Stop interrupted a ball at h = 0.01 in 89–156 ms and a Python loop in
    85 ms. Before the seed polls the mesher took 1.7 s to stop.
* **Exit criterion.** Example 14, CAD → mesh → elasticity, runs in the
  end-to-end test. It prints the mesh report and shows its panel. The test
  also covers:
  * the Mesh button, P1 and P2, with the report's histogram;
  * reselecting the part;
  * isolation, and Stop interrupting the mesher and a loop without a
    restart;
  * a second page without isolation, where Stop restarts Python.
* **Tests.**
  * Rust: progress stages and cancellation in refinement and optimisation.
  * Python:
    * the report, the angles of a regular tetrahedron, progress, and an
      exception from progress stopping the mesh;
    * the Workbench helper's `_viz_mesh`: shape, assembly with P2, the
      default h, and the report of a script's mesh.

---

## 1. What to copy

### 1.1 springrep's modules depend on each other heavily

Ignoring test code, `src/` is 156k lines. The main modules all import from
each other:

| module | lines | imports from |
|---|---|---|
| blend | 44.6k | boolean, check, distance, edit, geom, loft, measure, mesh, pick, primitive, profile, rays, sew, step, sweep, topo |
| sweep | 21.7k | blend, boolean, check, geom, loft, measure, mesh, primitive, profile, rays, sew, step, topo |
| boolean | 19.5k | check, codec, edit, geom, measure, mesh, profile, rays, sweep, topo |
| step | 12.6k | boolean, check, edit, geom, measure, mesh, primitive, sew, topo |
| edit | 12.5k | blend, boolean, check, geom, loft, measure, mesh, pick, primitive, profile, rays, sheet, step, sweep, topo |
| geom | 12.0k | loft, mesh, profile, sweep |
| topo | 3.6k | boolean, check, codec, distance, edit, geom, measure, mesh, rays, step |
| mesh, rays, distance, measure, check, … | 2–5k each | most of the above |

I tried removing modules and compiling what was left:

| removed | result |
|---|---|
| `draw`, `overlap`, `probe` | builds cleanly (about 2.6k lines saved) |
| plus `sheet` | 2 unresolved imports (`measure::section` builds sections by thickening a sheet) |
| plus `step` | 4 (`edit::affine`, `sew`, `step` types used in `topo`) |
| plus `blend` | 10, then more type errors behind them (`edit` draft and rounded, `pick`, `sweep::solid`) |

Cutting out fillets, STEP or edit operations means rewriting code across
the kernel. These are also features users of a CAD tab will expect. So
**the relevant part is all of `src/`**. Every edit to the copy is one more
local patch to maintain against upstream.

### 1.2 Recommendation

Copy `src/` and `build.rs` verbatim, including the unit tests (`tests.rs`
files and inline `#[cfg(test)]` modules, about 26k lines, plus the 244 kB of
STEP fixtures under `src/step/fixtures`). Also copy `README.md`, because
`lib.rs` includes it as the crate's docs, plus `clippy.toml` and both licence
files. Skip the integration tests (`tests/`: 47k lines and 2.9 MB of
fixtures), except a small selected subset (§1.5).

On this machine the unit tests ran as **1373 passed, 3 ignored, in 116 s**,
or 3 min 55 s including the release test build. That is affordable in CI and
is the safety net for the local patches.

Optionally drop `draw` and `overlap`, which nothing else imports: delete one
line each from `lib.rs` and `ctx/mod.rs`. This saves little and adds a patch,
so I'd keep them.

### 1.3 Layout: a Cargo workspace

The root crate stays `skfemx` (the PyO3 `_core`), with two new crates
beside it.

```text
Cargo.toml                      [workspace] members = ["crates/*"]; skfemx gains feature "cad"
crates/
  springrep/                    vendored kernel, edition 2024, no dependencies
    Cargo.toml                  name = "springrep", version = "2.5.0", license = "MIT OR Apache-2.0"
    build.rs  src/  README.md  clippy.toml  LICENSE-MIT  LICENSE-APACHE
    VENDORED.md                 upstream version, crates.io sha256, list of patches
    patches/0001-rust-1.93.patch
  delmesh/                      the G2 mesher (pure Rust, no PyO3)
    Cargo.toml                  deps: springrep (optional feature "springrep", default on)
    src/…                       see §3.1
src/cad.rs                      PyO3 bindings: Shape, Profile, assembly, mesh()
python/skfemx/cad/__init__.py   the Python API
LICENSES/springrep-MIT.txt
scripts/vendor_springrep.py     download, check, extract, patch, test
```

Why separate crates rather than files under `src/`:

* springrep uses edition 2024 and its own clippy rules (it bans
  `std::collections::HashMap` because iteration order would break its
  determinism).
* The kernel compiles once and is cached: its release build takes about
  1.5 min, and edits to skfemx do not rebuild it.
* `cargo test -p springrep` and `cargo test -p delmesh` run without
  Python.
* Keeping the kernel in its own directory makes diffing against upstream
  easy.

In the root `Cargo.toml`:

```toml
[features]
default = ["parallel", "metis", "cad"]
cad = ["dep:springrep", "dep:delmesh"]

[dependencies]
springrep = { path = "crates/springrep", optional = true }
delmesh   = { path = "crates/delmesh", optional = true }
```

The CI "serial" job builds with `--no-default-features --features metis`, so
it needs `,cad` added to keep the CAD tests running there.

### 1.4 Patches

`0001-rust-1.93.patch` rewrites the three constructs that keep the crate off
Pyodide 314's Rust 1.93:

| file | construct | rewrite |
|---|---|---|
| `src/edit/near.rs:999` | `if let` guard in a `match` | nested `if let` inside the arm |
| `src/edit/near.rs:1075` | `slice::array_windows` | `windows(2)` with `[a, b]` destructuring |
| `src/ctx/context.rs:135` | `AtomicU64::try_update` | `fetch_update` (stable for a long time) |

Run `cargo +1.93.0 check -p springrep` in CI so new upstream code using
newer features gets caught at upgrade time.

Nothing else is patched at the start. The mesher uses springrep's **public**
API only (§3.2), so no `pub(crate)` items need opening up. The one possible exception is the face test `Outline::locate`, if fast projections need it.

### 1.5 Sync policy

`scripts/vendor_springrep.py VERSION` does the following:

1. Downloads `springrep-VERSION.crate` from crates.io and checks its sha256
   against the crates.io index.
2. Replaces `crates/springrep/{src,build.rs,README.md,clippy.toml,LICENSE-*}`.
3. Applies `patches/*.patch` and rewrites `VENDORED.md`.
4. Runs `cargo test -p springrep --release`, `cargo +1.93.0 check -p springrep`
   and the CAD tests.

Upstream released 12 versions in 31 days, with API changes. Upgrade
deliberately (for a needed fix or feature), never automatically. Each upgrade
is one PR containing only the vendoring diff.

Integration tests worth carrying, as `crates/springrep/tests/` with their
fixtures: `imprint`, `classify`, `nearest`, `distance`, `booleans`,
`history`. These cover exactly the APIs the mesher and the tags rely on.

### 1.6 Checks before anything else

* **Emscripten target.** `wasm32-unknown-unknown` checks cleanly, but
  `wasm32-unknown-emscripten` (what Pyodide uses) has never been tried. With
  no threads, `available_parallelism()` should fail on Emscripten, so
  `threads::spread` would use one thread and never spawn. Confirm that with
  a real Pyodide build that runs a boolean, a fillet, `Rays::holds` and
  `tessellate`.
* **Wheel size and startup.** Linking the kernel adds an estimated
  2.5–3 MB gzipped to every Workbench start (17.7 MB today). Measure it.
  If it is too much, the same crates can later produce a second wheel. The
  code layout above does not change for that.

---

## 2. The Python API and the Workbench (before the mesher)

This work runs in parallel with §3. Bindings in `src/cad.rs`:

* `PyShape` holds an `Arc<springrep::topo::Brep>` and is immutable.
* `PyProfile` and `PyFrame`.
* Free functions for profiles, sweeps, primitives, booleans, blends,
  `shell`, `draft`, `imprint`, STEP, `measure`, `tessellate`.
* Every springrep `Error` becomes a Python exception carrying springrep's
  message.

Python side (`python/skfemx/cad/__init__.py`):

```python
from skfemx.cad import *

plate = extrude(rect(60, 40), 8, name="plate")
bore  = extrude(circle(d=12), 10, at=(0, 0, -1), name="bore")
part  = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")
part.volume, part.area, part.bbox, part.names()     # ['bore.side', 'plate.end', …]
part.save("part.step"); Shape.load("part.step")
part.surface()          # MeshTri with 3 coordinates, subdomains = face names (for viewing)
part.show()             # plot in the viewer, coloured by face

asm = assembly(steel=part, rubber=gasket)           # boolean.imprint, conformal contacts
```

* **Memo cache.** Each operation is memoised in the worker on a hash of its
  inputs and arguments, so re-running an edited Geometry script only
  recomputes what changed.
* **Geometry tab.** Two editors share one Pyodide namespace: the *Geometry*
  editor publishes `model`, and the *Analysis* editor uses it.
* **Picking.** The viewer already picks (`pick(px, py)` in
  `visuals/web/viewer.js`). Extend it to return the picked cell, map that to
  its face names, and send a message that inserts `"bore.side"` at the
  Analysis editor's cursor.
* **STEP files.** Add `.step`/`.stp` to the existing upload and drop flow.

Exit criteria:

* `tests/test_cad.py` passes: volumes against closed forms, names after
  booleans and fillets, a STEP round trip, imprint contacts.
* The bracket example runs in the Workbench.

---

## 3. G2: Delaunay refinement driven by the exact geometry

### 3.1 `crates/delmesh` modules

```text
predicates.rs   orient3d, insphere, power test (orient4d of lifted points), each with a float
                filter and an exact fallback on Shewchuk's expansion arithmetic (public domain)
triangulation.rs  3D regular (weighted Delaunay) triangulation: flat arrays, Bowyer-Watson, walks,
                hidden points, symbolic perturbation
domain.rs       trait Domain: the questions the mesher asks about the geometry
cad.rs          impl Domain for springrep (feature "springrep")
implicit.rs     impl Domain for analytic shapes (ball, torus, box, unions): tests and references
features.rs     feature graph: patches, curves, corners; protecting balls
complex.rs      which cells are in the domain (with labels), restricted facets with their patch,
                each vertex's dimension and index
refine.rs       the refinement loop: queues, criteria, encroachment, caps, cancellation
extract.rs      plain tet mesh: p, t, boundary triangles and patches, feature segments, labels
optimize.rs     quality measures, boundary-constrained smoothing, flips, edge removal
curved.rs       P2 nodes on the exact geometry, Jacobian checks
report.rs       counts, quality histogram, timings
```

### 3.2 The `Domain` trait and the springrep implementation

```rust
pub trait Domain {
    fn bbox(&self) -> Aabb;
    /// Subdomain label of p: 0 outside, 1..=n for the parts.
    fn label(&self, p: [f64; 3]) -> u32;
    /// Crossings of the segment a→b with the boundary: (point, patch).
    fn crossings(&self, a: [f64; 3], b: [f64; 3], out: &mut Vec<Crossing>);
    /// Patches (surface pieces), curves (feature edges), corners, and how they meet.
    fn features(&self) -> &FeatureGraph;
    fn curve_eval(&self, c: CurveId, t: f64) -> ([f64; 3], [f64; 3]);   // point, tangent
    fn curve_project(&self, c: CurveId, p: [f64; 3], hint: f64) -> f64;
    fn patch_project(&self, s: PatchId, p: [f64; 3], hint: Option<[f64; 2]>) -> ([f64; 3], [f64; 2], [f64; 3]);
    fn seeds(&self, s: PatchId, out: &mut Vec<[f64; 3]>);              // a few points on each patch
}
```

Each method maps onto springrep's public API (all checked in 2.5.0):

| trait method | springrep |
|---|---|
| `label` | `rays::Rays::holds(p)` for each part of an imprinted assembly (one `Rays` per part, built once per `mesh()` call). Natively about 2.4 µs per point. |
| `crossings` | `Rays::cast(o, d, range)` returns a `Hit { t, point, face, normal, on_edge }`. Map `face` to its patch. For `on_edge`, use the incident patches. |
| `features` | built from `Brep::face_ids`, `edge_ids`, `vertex_ids`, `edge(e).{curve, range, start, end}`, `edge_uses(e)` → `coedge_face`, and `face(f).names` |
| `curve_*` | `Curve::d1`, `Curve::project(p, t0, t1)` |
| `patch_project` | Exact: `distance::Nearest::of(b, &Selection::faces(patch faces)).to(p)` gives the closest point on the trimmed faces. Fast path: `Surface::project_near_at(p, hint)` → (uv, point, normal) for points well inside a face. The face test springrep uses internally (`Outline::locate`) is private; making it public would be the first candidate for a local patch, if the fast path needs it. |
| `seeds` | vertices of `mesh::tessellate` (coarse), per face |
| sizes and curvature | `measure::curvature(b, p)`, `measure::bbox`, `probe::thin_places` (optional) |

`Rays<'a>` borrows the `Brep` and is not `Send`, so the springrep domain lives
inside the `mesh()` call and the mesher is single-threaded. That is the only
option on Pyodide anyway. Native parallelism would come later, with
one `Rays` per thread.

**Patches and features.**

1. **Patches.** Merge faces into *patches* across edges that are neither
   name boundaries nor creases. Two faces join when they carry the same set
   of names **and** meet smoothly (dihedral turn below `feature_angle`,
   default 15°). This avoids protecting edges between pieces of one surface,
   for example where a boolean split a face.
2. **Feature curves.** Every edge between different patches is a feature
   curve, and so is every edge with more than two faces (imprint contacts).
   Seams (a face meeting itself) and poles (edges with no curve) are not
   features.
3. **Corners.** Endpoints of feature curves where the curve is not continued
   smoothly by exactly one other feature curve.

Patch names are the face names. A face with no name gets `face<id>`.

### 3.3 The weighted Delaunay core

Data layout:

* `cells: Vec<[u32; 4]>` (positively oriented), `nbr: Vec<[u32; 4]>` (the
  neighbour opposite each vertex).
* `gen: Vec<u32>`: generation stamps that let queue entries detect dead
  cells.
* A free list for dead cells.
* Per vertex: `point`, `weight`, `vcell`, `dim` (0 corner, 1 curve,
  2 patch, 3 volume) and `index` (`CornerId`, `CurveId` or `PatchId`).
* **No infinite vertex.** Eight weight-0 points on a box five times the
  domain's diameter enclose everything, so every facet has a finite dual
  segment. Cells touching them are outside the domain (label 0).

Algorithms:

* **Insertion.** Bowyer–Watson. Locate the point with a remembering
  stochastic visibility walk (Devillers, Pion and Teillaud 2002) from a
  hint cell. Grow the conflict region by power tests with a breadth-first
  search, then re-star it. If the point lies inside an existing ball with
  more power, it is *hidden*: record it and do not insert.
* **Degeneracies.** Symbolic perturbation of the power test by vertex index
  (Devillers and Teillaud 2011, *Perturbations for Delaunay and weighted
  Delaunay 3D triangulations*), so co-spherical inputs such as lattices,
  boxes and symmetric CAD always give a valid triangulation.
* **Order.** Batch insertions (protecting balls, seeds) go in BRIO order
  with a Hilbert sort inside each round (Amenta, Choi and Rote 2003).
  Refinement points use the offending cell as the walk hint.
* **Predicates.** Float evaluation with a static or semi-static error bound.
  When the sign is uncertain, evaluate exactly with expansion arithmetic
  (Shewchuk 1997). The power test is the 5×5 lifted determinant with
  `|p|² − w`.
* **Determinism.** Same input, same mesh, on any number of threads.
  Insertion order is fixed, priority ties break on an insertion counter, and
  iteration never depends on a `HashMap`. This follows skfemx's and
  springrep's bitwise-reproducibility rule. Across platforms it holds only
  for the mesher's own arithmetic: M0 showed that springrep's answers differ
  between native builds and Pyodide (§M0 results), so a mesh built on
  springrep geometry can differ too.

Tests:

* random points, lattices, points on a sphere, coincident points (hidden);
* checks of local regularity on every facet, Euler characteristic, and
  total volume equal to the bounding hull;
* a benchmark of 10⁶ random points natively and in Pyodide.

### 3.4 Protecting balls along features

Specification, from Cheng, Dey and Shewchuk 2012 (*Delaunay Mesh
Generation*, the chapters on piecewise smooth complexes), Dey and Levine
2009 (DelPSC) and Jamin et al. 2015 (CGALmesh). Only the papers are used,
not CGAL's code.

1. **Corners.** Radius `r_v = min(size(v), ½·d(v, non-incident features), ⅓·length of each incident curve)`.
   The distance comes from `distance::Nearest` over the non-incident edges.
2. **Curves.** Walk each curve by arc length from corner ball to corner
   ball. Place centres on the curve with `r = min(size(x), local feature size)`
   so that:
   * consecutive balls overlap;
   * the arc between two consecutive centres stays inside their union;
   * no centre lies inside another ball.

   The length comes from integrating `|Curve::d1|` with Gauss rules.
3. **Disjointness.** A box tree over all balls finds non-adjacent pairs that
   intersect, whether on the same curve or on different ones. Shrink and
   split the larger ball of each such pair, and repeat until none are left.
4. **Insertion.** Insert every ball as a weighted point with `w = r²`,
   `dim` 0 or 1. Then insert the seeds as patch points (`dim` 2, weight 0).
5. **Check after refinement.** Every pair of consecutive centres must be a
   Delaunay edge. If one is not, split the balls of that pair and resume
   refinement locally. The chains of these edges become the mesh's feature
   segments, and later `m.paths`.

### 3.5 Refinement

A facet is **restricted** if its dual segment (between the orthocentres of
its two cells) crosses the boundary, or joins cells with different labels.
The crossing point `c` is its *surface centre*, and `c` lies on a patch `s`.
Results are cached per `(cell, facet)` with generation stamps, so a facet is
tested once while it lives.

Two queues are processed until empty, facets before cells:

| | Criterion (user parameter, default) | Action |
|---|---|---|
| **Facet** | topology: every vertex lies on `s` or on a curve or corner of `s` | insert `c` |
| | several crossings on different patches | insert the crossing farthest from the vertices |
| | size: surface ball radius `> facet_size(s)` (default `h`) | insert `c` |
| | shape: smallest angle `< facet_angle` (default 25°) | insert `c` |
| | approximation: facet circumcentre farther than `facet_distance` from `c` (default `h/10`) | insert `c` |
| | manifold: an edge with ≠ 2 restricted facets on its patch, or a vertex whose restricted facets do not form a disc | insert `c` of the largest such facet |
| **Cell** (label ≠ 0) | radius–edge ratio `> radius_edge` (default 2) | insert the orthocentre `o` |
| | circumradius `> cell_size(label)` (default `h`) | insert the orthocentre `o` |

Rules for the cell action:

* **Encroachment.** If `o` lies inside a restricted facet's surface ball,
  refine that facet instead (Oudot, Rineau and Yvinec 2005).
* **Protecting balls.** If `o` or `c` falls inside a protecting ball, do not
  insert it. If the triggering criterion is topology or manifold, split that
  ball instead. Otherwise accept the element. Quality near features at small
  input angles is not guaranteed by the theory either.

Safeguards:

* A vertex cap (default 2·10⁶) and a minimum size (1e-6 of the diameter)
  turn into a clear error, never a hang.
* A cancellation closure is polled every N insertions. The Workbench uses it
  through a `SharedArrayBuffer` when the page is cross-origin isolated, and
  otherwise terminates the worker.

Sizes are per patch (`facet_size={"bore.side": 0.4}`), per subdomain
(`cell_size={"rubber": 1.0}`) and global (`h`). Curvature comes for free from
the approximation criterion, and Delaunay refinement grades the sizes on its
own. A smooth size field `h(x)` (curvature and thickness from springrep,
Lipschitz gradation) can be added later behind the same queues.

Expected cost: each new cell or facet costs one `label` or one `crossings`
query. Mesh size and the oracle dominate: about 3 µs per query natively and
perhaps 2–4× that in wasm. Real numbers come in M3.

### 3.6 Extraction and tags

* **Tetrahedra.** Cells with label ≠ 0, renumbered, oriented positively. The
  orthocentre's label is the subdomain.
* **Boundary.** Restricted facets give triangles, each with its patch.
  Facets between labels `a` and `b` are interfaces, tagged `"a|b"`. Check
  that the boundary of the extracted tets is exactly the set of restricted
  facets. A mismatch is a refinement bug, so assert it in tests.
* **skfemx tags.** Build `MeshTet(p, t)`. Turn the triangles into facet
  indices with the existing `find_facets` (`src/lib.rs:242`), then call
  `with_boundaries({name: facets for every name of the patch})`. A facet
  can be in several boundaries, because a face can carry several names.
  Call `with_subdomains({part name: elements})`. The feature segments become
  edge indices through `find_edges` (`src/lib.rs:226`), named
  `"plate.end|bore.side"`, and go to `with_paths`.

### 3.7 Optimisation of the extracted mesh

The extracted mesh is no longer Delaunay. Improve it with operations that
need neither weights nor vertex removal from a weighted triangulation
(Klingner and Shewchuk 2007, *Aggressive tetrahedral mesh improvement*;
Shewchuk 2002 on edge removal; Freitag and Ollivier-Gooch 1997):

* **Quality measure.** The smallest sine of the dihedral angles, or the mean
  ratio (Liu and Joe 1994). The objective is to raise the worst element in
  each cavity.
* **Smoothing.** Interior vertices move freely (a nonsmooth max–min
  optimisation, or ODT as in Chen and Xu 2004). Patch vertices move in the
  tangent plane and are projected back with `patch_project`. Curve
  vertices slide with `curve_project`. Corners stay fixed.
* **Topology.** 2-3 and 3-2 flips, edge removal and multi-face removal, never
  across a boundary or interface facet.
* **Determinism.** Passes run in a fixed order and stop when the worst
  quality no longer improves.
* **Report.** Minimum and maximum dihedral angle, a histogram, counts per
  tag, and timings, attached to the mesh as `m.mesh_report`.

### 3.8 P2 geometry (`MeshTet2`)

1. **Midpoints.**
   * An edge whose two vertices lie on patch `s` (including that patch's
     curves and corners) and that belongs to a boundary facet of `s`:
     project its midpoint onto `s`, using hint uv values stored on the
     vertices.
   * An edge along a feature: project onto the curve.
   * An interior edge: straight midpoint.
2. **Validity.** Check the Jacobian determinant of each curved tet with
   Bernstein coefficients (Johnen, Remacle and Geuzaine 2013), which bounds
   it from below over the whole element. Where it is not positive, first
   reduce that element's boundary displacement, then try the optional
   relaxation. The relaxation solves a P2 linear-elasticity problem with
   skfemx itself, with the boundary displacement as Dirichlet data
   (Persson and Peraire 2009). It is written in Python on top of the mesh.
3. **Output.** 10-node connectivity in skfemx's local P2 order, then
   `MeshTet2(doflocs, t10)`, which `_QuadraticMesh` already accepts. The
   tags are shared with the linear mesh.

### 3.9 The Python API

```python
m = part.mesh(h=2.0)                                  # MeshTet (lazy, like every skfemx mesh)
m = part.mesh(h=2.0, order=2,                         # MeshTet2 on the exact geometry
              facet_size={"bore.side": 0.4}, facet_distance=0.05,
              facet_angle=25, radius_edge=2.0, feature_angle=15,
              optimize=True, max_vertices=2_000_000)
m.boundaries["bore.side"], m.boundaries["plate.start"]
m.paths["plate.end|bore.side"]
asm.mesh(h=1.0).subdomains["steel"], .boundaries["steel|rubber"]
m.mesh_report                                        # quality, counts, timings
```

For tests, `delmesh` also exposes analytic domains with the same options:
`MeshTet.init_implicit("ball" | "torus" | …, h=…)`.

---

### 3.10 Adaptive meshing

All three routes give conforming meshes, boundary vertices on the exact
geometry, and exact tags:

| Route | How | Nested | Coarsens | When |
|---|---|---|---|---|
| **1. Remesh from a size field** | estimate the error, turn it into target sizes, run G2 again with those sizes, interpolate the solution onto the new mesh | no | yes | **M3** |
| 2. Continue the triangulation | insert the marked cells' orthocentres into the kept regular triangulation and rerun the queues | no | no (needs vertex removal) | later, if remeshing is too slow |
| **3. Bisect, then snap** | skfemx's `refined(marked)` (longest-edge bisection), then each new boundary vertex projected onto its CAD face or edge, with an inversion check | yes (AFEM theory applies) | no | **follow-up after M3** |

Route 1 in M3:

* The size field is the smallest of three parts:
  * a uniform `h`;
  * a background mesh with vertex values, linear on its tets (found
    through a bucket grid);
  * a sampled grid (trilinear), which is how a Python callable is
    evaluated: once, vectorised, on a grid, instead of once per query.
* The background values are graded first: `h_i <= h_j + g |x_i - x_j|`
  along its edges, by a Dijkstra-like pass.
* `Shape.mesh(size=(m, h_per_element))` takes the previous mesh and its
  target sizes. A helper, `refine_sizes(m, eta, theta, factor)`, marks the
  Dörfler set of the error indicators `eta` and returns `factor * h_K` there
  and `h_K` elsewhere.

Route 3 (follow-up): the mesh keeps, for each boundary vertex, its CAD face
or edge (from the tags). `refined()` on a mesh made by G2 projects the new
midpoints with `Surface::project_near` or `Curve::project`, rejects a
projection that inverts an element (and keeps the straight midpoint), and
offers `smoothed()` afterwards. It works with `curved=True` P2 meshes too.

## 4. Milestones

| | What | Exit criteria | Estimate |
|---|---|---|---|
| **M0** Vendor | workspace, `crates/springrep` with the Rust 1.93 patch, licences, `vendor_springrep.py`, CI (`cargo test -p springrep --release`, `cargo +1.93.0 check`), Pyodide build | Native and Pyodide wheels build. A PyO3 smoke call (extrude, fillet, `Rays::holds`, `tessellate`) passes in CPython and in `scripts/pyodide_test.mjs`. Wheel size and startup measured. | 2–4 days |
| **M1** CAD API and tab | §2 | `tests/test_cad.py`; bracket and flanged-tube examples in the Workbench; face picking inserts names | 1–2 weeks |
| **M2** Delaunay core | §3.3 | regularity and Euler checks on random, lattice and spherical sets; 10⁶ points benchmarked natively and in Pyodide; deterministic | 2–3 weeks |
| **M3** G2 on smooth domains | `Domain`, implicit and springrep sphere and torus, §3.5 without features, §3.6, size fields and adaptive remeshing (§3.10 route 1) | ball: boundary is a closed manifold, volume error O(h²) against 4π/3, `MeshTet.init_ball` as reference; springrep sphere and torus; Poisson on the ball converges at the P1 rate; an adaptive loop refines where the indicator is large | 2–3 weeks |
| **M4** Features | §3.2 patches, curves and corners; §3.4; facet topology criterion; paths | box, plate with filleted bore, bracket, flanged tube, cone apex, a thin wall: every face name present; area per tag equals `measure::area(face)` to O(h²); a P1 patch test on each part | 2–3 weeks |
| **M5** Optimisation | §3.7 | min dihedral ≥ 10° on the whole suite and ≥ 15° on smooth parts; histograms in the report | 1–2 weeks |
| **M6** Assemblies and P2 | imprint labels, interfaces, §3.8 | two-material conductivity with a known interface solution; P2 on the ball: L2 error O(h³), against O(h²) with straight sides; no negative Jacobians on the suite | 1–2 weeks |
| **M3b** Bisect and snap | §3.10 route 3 | refined G2 meshes keep their boundary vertices on the CAD; no inverted elements on the suite | 3–5 days |
| **M7** Workbench meshing | Mesh button, preview with clipping, quality histogram, cancellation, timings in Pyodide | end-to-end CAD → mesh → elasticity example in the Workbench | 1 week |

The total is about 3–4 months of focused work. Each milestone fits in one or
two PRs.

M2 and M3 depend only on the implicit domains, so they can start before M1
is finished.

### Test suite

`crates/delmesh/tests/` and `tests/test_meshgen.py`:

* **Invariants on every mesh.** Positive volumes; a watertight, manifold
  boundary; boundary = restricted facets; every tag non-empty; total volume
  ≈ `measure::volume` (or the closed form); determinism (two runs give
  identical bytes).
* **Geometry suite.** Ball, torus, box, cylinder, cone (apex),
  bored-and-filleted plate, bracket, flanged tube, a thin-walled shell, a
  two-part imprint, and one imported STEP part.
* **Convergence.** P1 and P2 Poisson and elasticity on the ball and the
  plate, run through skfemx.
* **Reference.** Optionally, Gmsh as a black-box comparison (quality
  histograms only), in the `compare` CI job.

---

## 5. Risks

| Risk | Mitigation |
|---|---|
| Robustness of weighted Delaunay (predicates, degeneracies, hidden points) | Exact fallback and symbolic perturbation from the start; adversarial tests in M2 before any meshing |
| Protection at small input angles and at imprint contacts with four faces | Ball-splitting loop, the facet topology criterion, and accepting lower quality near such features; cone apex and contact cases in the suite |
| Oracle consistency (a crossing exactly on an edge, grazing rays, `holds` near the surface) | Use `on_edge` patch sets. If the labels differ but no crossing is found, bisect with `label` and take the patch from `distance::Nearest` |
| Oracle cost in Pyodide | Per-facet result cache; skip casts for facets whose dual segment's box is far from the boundary box tree; measure in M3 |
| Upstream churn and a diverging copy | Verbatim copy with one small patch; deliberate upgrades through the script; carried integration tests |
| Startup size | Measure in M0; split into a second wheel if needed, keeping the crates |
| Clean room | Work from the papers and books in §3 only. Do not open CGAL, TetGen, Gmsh or Netgen sources. Give an LLM the papers and this specification, not "do it like X". List the sources in each module header |

---

## 6. Licences

* springrep is MIT OR Apache-2.0: choose MIT. Keep both licence files in
  `crates/springrep/` and add `LICENSES/springrep-MIT.txt`, so the wheel
  ships it through `license-files`.
* Shewchuk's predicates and expansion arithmetic are public domain. Credit
  them in `predicates.rs`.
* Everything else in `delmesh` is new code under skfemx's licence.
