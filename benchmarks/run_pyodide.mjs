// Run a benchmark script inside Pyodide under Node.js.
//
//   node benchmarks/run_pyodide.mjs <script.py> [script args...] -- <skfemx wasm wheel> [more wheels...]
//
// Pyodide comes from the `pyodide` npm package (npm install pyodide@314.0.8), or from an
// unpacked Pyodide release given with PYODIDE_DIR=/path/to/pyodide/. numpy and scipy are
// loaded from Pyodide's package index; scikit-fem is installed from PyPI with micropip
// unless a scikit-fem wheel is passed after `--`.
import { readFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const argv = process.argv.slice(2);
const sep = argv.indexOf("--");
if (sep < 1 || sep === argv.length - 1) {
  console.error("usage: node run_pyodide.mjs <script.py> [args...] -- <skfemx wheel> [wheels...]");
  process.exit(2);
}
const [script, ...args] = argv.slice(0, sep);
const wheels = argv.slice(sep + 1).map((w) => resolve(w));

const { loadPyodide } = process.env.PYODIDE_DIR
  ? await import(pathToFileURL(resolve(process.env.PYODIDE_DIR, "pyodide.mjs")).href)
  : await import("pyodide");
const py = await loadPyodide({
  ...(process.env.PYODIDE_DIR ? { indexURL: resolve(process.env.PYODIDE_DIR) + "/" } : {}),
  stdout: (s) => console.log(s),
  stderr: (s) => console.error(s),
});
console.log(`# Pyodide ${py.version}`);
await py.loadPackage(["numpy", "scipy", "micropip"], { messageCallback: () => {} });

py.FS.mkdirTree("/wheels");
for (const w of wheels) py.FS.writeFile("/wheels/" + basename(w), readFileSync(w));
const names = wheels.map((w) => "emfs:/wheels/" + basename(w));
const needSkfem = !wheels.some((w) => basename(w).startsWith("scikit_fem"));
await py.runPythonAsync(`
import micropip
for w in ${JSON.stringify(names)}:
    await micropip.install(w, deps=False)
if ${needSkfem ? "True" : "False"}:
    await micropip.install("scikit-fem")
`);

// copy the benchmarks folder so that `from _common import ...` works
const here = dirname(resolve(script));
py.FS.mkdirTree("/bench");
for (const f of ["_common.py", basename(script)]) {
  py.FS.writeFile("/bench/" + f, readFileSync(resolve(here, f)));
}
py.globals.set("ARGS", py.toPy([basename(script), ...args]));
await py.runPythonAsync(`
import sys, os, runpy
sys.argv = list(ARGS)
sys.path.insert(0, "/bench")
os.chdir("/bench")
runpy.run_path("/bench/" + sys.argv[0], run_name="__main__")
`);
