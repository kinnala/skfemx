# Benchmarks

| Script | What it measures | Needs |
|---|---|---|
| `vs_skfem.py` | scikit-fem vs skfemx end to end (mesh, basis, assembly, condense, solve), same code for both | scikit-fem |
| `solvers.py` | skfemx's own sparse LU/Cholesky vs `scipy.sparse.linalg.spsolve`, one-shot and with a reused analysis | — |
| `orderings_check.py` | ordering chosen, nnz(L) and flops per matrix (AMD and default policy); `--json`/`--check` for regression checks, `--timing` for AMD alone | — |
| `metis_ordering.py` | fill-reducing orderings for the Cholesky on 3D meshes: auto, BFS nested dissection, built-in METIS, AMD | `pymetis` (optional reference) |
| `scaling.py` | thread scaling stage by stage (mesh, topology, dofs, assembly, condense, analysis, factorization, solve), one subprocess per thread count (`RAYON_NUM_THREADS`), with a SHA-256 of each solution to check bitwise determinism; `--json` | — |
| `iterative.py` | conjugate gradients (Jacobi) vs Cholesky (one-shot and with reused analysis) for 1..N threads, scipy `cg` + `build_pc_diag` as the iteration-count reference; `--memory` for peak RSS | scikit-fem for the reference (optional) |
| `curved.py` | assembly on quadratic (MeshTet2, MeshTri2 sphere) and surface meshes against linear meshes of the same size and scikit-fem | scikit-fem master (optional) |
| `assembly.py` | bilinear-form assembly (time in the Rust core, one-shot, `cache=True`) for 1 and N threads, against scikit-fem's `cforms` (or plain scikit-fem) | scikit-fem master + C compiler for `cforms` (optional) |
| `families.py` | assembly of every element family (H1 low and high order, Mini, CCR, RT, BDM, Nédélec on all cells) against scikit-fem's compiled `CBilinearForm` on the same meshes, 1 or N threads (`--threads`, `--cases`, `--json`) | scikit-fem master + C compiler (plain scikit-fem otherwise) |
| `convergence.py` | L2 errors and rates of a smooth Poisson problem for `ElementLinePp`, `ElementTriP`, `ElementQuadP`, `ElementTetP` and `ElementHexP` of degree 1..8 (`--cells`, `--pmax`) | — |
| `quadrature.py` | quadrature-point data: a coefficient as quadrature data vs in the form language, `interpolate(callable)` materialization vs NumPy, inlined expression field vs materialized data, `project` first and repeated | scikit-fem (optional reference) |

Every script prints best-of-N wall times in milliseconds, and has `--quick`
(small cases), `--full` and `--reps N` (except `convergence.py`). Run them from the repository root or
from this folder.

## Natively (CPython)

```bash
# from the repository root, in a virtual environment (Python ≥ 3.10, Rust stable)
pip install maturin numpy scipy scikit-fem pymetis
maturin develop --release              # builds and installs skfemx with METIS and threads

python benchmarks/vs_skfem.py
python benchmarks/solvers.py
python benchmarks/metis_ordering.py --quick     # drop --quick for the ~200k-dof cases (several GB of RAM)
python benchmarks/metis_ordering.py 0 4         # selected cases by number
```

`maturin develop --release` matters: a debug build is 10–50× slower.
Threads are on by default (rayon); set `RAYON_NUM_THREADS=1` for
single-thread numbers comparable to WebAssembly.

Thread scaling (each case in a fresh process per thread count; the default
thread counts are 1, 2, 4, ... up to `os.cpu_count()`):

```bash
python benchmarks/scaling.py --json scaling.json
python benchmarks/scaling.py --threads 1,4 --cases 0,4   # selected cases and thread counts
```

Every case prints the solution's SHA-256 prefix per thread count and a final
line saying whether all thread counts gave bitwise identical solutions.

## In WebAssembly (Pyodide under Node.js)

1. Get the skfemx Pyodide wheel: either the prebuilt one in
   `skfemx-demo/wheels/`, or build it with `scripts/build_wasm.sh`
   (see the main README; output in `dist-wasm/`).
2. Install Pyodide 314.0.8 (Python 3.14, the ABI of the wheel):

   ```bash
   cd benchmarks && npm install pyodide@314.0.8 && cd ..
   ```

3. Run any script through `run_pyodide.mjs`. Arguments before `--` go to the
   script; after `--` come the wheels to install:

   ```bash
   W=dist-wasm/skfemx-0.1.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl
   node benchmarks/run_pyodide.mjs benchmarks/vs_skfem.py -- $W
   node benchmarks/run_pyodide.mjs benchmarks/solvers.py -- $W
   node benchmarks/run_pyodide.mjs benchmarks/metis_ordering.py --reps 2 -- $W
   ```

numpy and scipy are downloaded from Pyodide's CDN, and scikit-fem from PyPI
(pass a scikit-fem wheel after `--` to use a specific version). To use an
unpacked Pyodide release instead of the npm package, set
`PYODIDE_DIR=/path/to/pyodide/`.

In Pyodide the scripts default to `--quick`, everything runs on one thread,
and the 32-bit address space limits problem size to about 4 GB; `--full`
forces the large cases anyway.

## Reading the results

- `vs_skfem.py` compares sorted solution values, because the two packages
  number edge and vector DOFs differently; differences around 1e-8 in Stokes
  come from the 1e-8 pressure regularisation.
- `metis_ordering.py`: *analyze* is ordering plus symbolic analysis, which
  skfemx caches per sparsity pattern, so repeated solves (Newton with
  `cache=True`, time stepping) cost *factor* + *solve* only. *auto* runs METIS
  only when the predicted factorization saving exceeds METIS's own run time, so
  it can pick ND for one-shot solves where METIS has fewer flops.
- skfemx's `MeshTet.refined()` splits each octahedron along its shortest
  diagonal, unlike scikit-fem, so refined tet meshes (and their matrices)
  differ between the packages; `vs_skfem.py` uses `init_tensor` tet meshes,
  which are identical in both.
