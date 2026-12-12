# skfemx

A prototype of a scikit-fem-like finite element package with a Rust core
(PyO3 + [faer](https://github.com/sarah-quinones/faer-rs)), intended to run
both in CPython and in Pyodide.

```python
from skfemx import *
from skfemx.helpers import dot, grad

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
x = solve(*condense(A, b, D=basis.get_dofs()))   # assembly + faer LU here
```

The script is valid scikit-fem code: replacing `skfemx` with `skfem` gives the
same numbers (see `tests/test_vs_skfem.py`).

## What is implemented

| Feature | Status |
|---|---|
| Meshes | `MeshTri`, `MeshQuad`, `MeshTet`, `MeshHex` (`*1` aliases): default unit square/cube, `(p, t)` constructor, `init_tensor`, `refined(n)`, `with_boundaries`, `boundary_facets`, `facets_satisfying` |
| Elements | `ElementTriP1/P2`, `ElementQuad1/2`, `ElementTetP1/P2`, `ElementHex1/2` |
| Vector/mixed | `ElementVector(e)`, `ElementComposite(e1, e2, ...)` and `e1 * e2` |
| Bases | `Basis`/`CellBasis`, `FacetBasis` (boundary or any facet set; `w.n`), `intorder=` |
| Nonlinear | `NonlinearForm` (as in scikit-fem master's `skfem.autodiff`): residual `form(u, v, w)` or energy `form(u, w)` with `hessian=True`; `assemble(basis, x=..., cache=True)` returns the lazy pair `(J, -F)` |
| Forms | `BilinearForm`, `LinearForm`, `Functional`; composite signatures `a(u, p, v, q, w)`; two-basis assembly `asm(form, ubasis, vbasis)` |
| `w` | `w.x`, `w.n`, `w.h`, constants, dof vectors / `basis.interpolate(x)` as fields (`w['u']`, `w.u`, `grad(w['u'])`) |
| Helpers | `grad, d, div, curl, sym_grad, dot, ddot, mul, prod, trace, transpose, eye, identity, det, inv, cross, mag`; numpy ufuncs (`np.sin`, `np.exp`, `np.sqrt`, …) inside forms |
| Linear algebra | lazy `A + B`, `c * A`, `A.T`, `A @ x`, `bmat`, `concatenate`, `condense`, `solve(..., solver="lu" \| "cholesky" \| callable)`, `.to_scipy()`, `.toarray()` |
| Dofs | `get_dofs()`, `get_dofs(name \| {names} \| predicate \| facet indices)`, `.all(["u^1^1", ...])` (skfem dof names), `basis.split(x)`, `doflocs`, `element_dofs` |

Reference cells (vertex, edge and facet orderings) follow scikit-fem, so `p`/`t`
arrays can be passed between the two libraries and nodal dof numbering agrees.

## Laziness

Constructing meshes, bases, forms, `asm(...)`, `condense(...)`, `bmat`, sums
and products only builds a graph. `solve` evaluates it: the mesh is refined,
topology and dof numbering are built, forms are traced and compiled, matrices
are assembled in Rust and the system is factorised with faer. Every node caches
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
* **Assembly (`src/assemble.rs`).** Elements are processed in chunks of 128
  (in parallel with rayon on native builds, serially on Emscripten). The
  tabulated coefficients are contracted with only the basis functions that each
  coefficient touches, which is what keeps vector and mixed elements cheap.
* **Linear algebra (`src/sparse.rs`).** A small CSC type handles sums,
  transposes, submatrices (condensation) and block matrices; `solve` hands the
  matrix to faer's sparse LU or Cholesky.
* **Quadrature.** Gauss–Legendre tensor rules on quads and hexes, and collapsed
  (Duffy) Gauss rules of any order on simplices. Default orders follow
  scikit-fem (`2 * maxdeg`, with total degree on tensor-product elements).

## Verification

`pytest tests` (75 tests, natively and inside Pyodide):

* agreement with scikit-fem to ~1e-12 on identical meshes for all 8 elements,
  with and without facet terms;
* optimal L2 convergence rates (P1/Q1: 2, P2/Q2: 3) for all 8 elements;
* divergence theorem on facets, linear-displacement patch tests for
  `ElementVector`, Taylor–Hood Stokes via `ElementComposite` equal to the `bmat`
  formulation, Newton for a nonlinear problem with fields (quadratic
  convergence), error messages.

The full suite passes for both the parallel build and the serial build
(`--no-default-features`, which is the code path Pyodide uses).

Rough timings on a 2-core sandbox (assembly / solve, in seconds):

| Problem | dofs | scikit-fem + SciPy | skfemx + faer |
|---|---|---|---|
| Tri P2, refined 7× | 66 049 | 0.13 / 0.89 | 0.10 / 0.47 |
| Hex Q2, refined 4× | 35 937 | 16.9 / 15.6 | 2.5 / 4.4 |
| Tet P2, refined 4× | 30 481 | 0.43 / 11.0 | 0.58 / 3.6 |

## Sparse direct solvers

`solve(...)` defaults to `solver="auto"`. A numerically symmetric matrix is
factored by Cholesky (half the work of LU), with LU as the fallback if it is not
positive definite; unsymmetric matrices go straight to LU. This is the
strategy of felupe-faer (symmetric factorisation first). `solver="lu"` and
`"cholesky"` select skfemx's own multifrontal solvers (`src/direct/`) directly;
faer remains available as `"faer-lu"` / `"faer-cholesky"`. In the Pyodide build,
faer's dense kernels (gemm) get their simd128 kernels through the `gemm-common`
feature `wasm-simd128-enable`, which is off by default even when the target
feature is on.

* **Analysis** (shared): symmetric structure of A + A^T, then an ordering by
  predicted work. AMD (faer's) for small problems; for medium ones AMD first,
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

Solve times (one-shot: analysis included and the symbolic cache cleared;
repeated: symbolic analysis reused by both libraries), speedup of skfemx over
faer:

| Problem | dofs | Wasm LU | Wasm Cholesky | native LU | native Cholesky |
|---|---|---|---|---|---|
| Stokes P2–P1, triangles | 36 483 | 4.2× (repeated 5.5×) | — | 1.5× (2.4×) | — |
| Stokes P2–P1, tetrahedra | 8 730 | 3.5× (4.9×) | — | 1.6× (2.2×) | — |
| Convection–diffusion P2 | 65 025 | 4.7× (6.4×) | — | 1.4× (3.5×) | — |
| Poisson P2, triangles | 65 025 | 3.9× (6.1×) | 1.3× (2.2×) | 2.2× (2.8×) | 0.9× (1.4×) |
| Poisson P2, tetrahedra | 2 695 | 2.2× (2.4×) | 1.3× (1.7×) | 1.2× (1.2×) | 0.9× (1.0×) |
| Elasticity Q1, hexahedra | 10 125 | 2.4× (2.4×) | 2.1× (2.4×) | 1.6× (1.1×) | 1.1× (1.0×) |

Against SciPy's `spsolve` (SuperLU) the LU is 2.1–5.7× faster in Pyodide and
2–3.6× faster natively. Wasm timings are from Pyodide 314 under Node 22,
native ones from a 2-core x86-64 VM with AVX-512. Both are single-threaded and
from a noisy VM, so they vary by about 20%. `tests/test_direct.py` covers random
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

`assemble(..., cache=True)` (on `NonlinearForm` and `BilinearForm`) keeps the
full element blocks, explicit zeros included, so the sparsity pattern does not
depend on the values. The COO to CSC map is cached per basis pair, and solves
of such matrices, including after `+`, scaling, `.T` and `condense` with the
same dofs, reuse faer's symbolic LU (or Cholesky) factorisation.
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

`node scripts/pyodide_test.mjs <pyodide dist> <wheels…>` runs the test suite
inside Pyodide under Node, from an extracted Pyodide release, so no CDN is
needed. All 53 tests pass there, including the scikit-fem parity tests. The CI
workflow `.github/workflows/wheels.yml` runs both steps.

## Known limitations

* No second derivatives (`dd`, `hessian`), no H(div)/H(curl) elements, no
  higher-order (curved) mappings, no complex forms, no adaptive refinement.
* Simplices use tabulated rules up to degree 5 (triangles) and 4 (tets),
  then collapsed Gauss rules, which need more points than optimal tabulated
  rules of the same degree.
* Tetrahedral `refined()` splits the inner octahedron along its shortest
  diagonal, so the meshes differ from scikit-fem's (and keep a better minimum
  quality). Pass scikit-fem's `p, t` to get identical meshes.
* Hex/quad meshes must follow scikit-fem's vertex ordering; `init_tensor`
  produces it.
* Form parameters must be numbers, small constant arrays or dof vectors, not
  arbitrary per-quadrature-point arrays.
* Interior-facet terms (`jump`/`average`) are not implemented; a `FacetBasis`
  on interior facets integrates from one side only.
