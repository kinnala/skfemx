// Run the skfemx test suite inside Pyodide under Node.
//
//   node scripts/pyodide_test.mjs <pyodide-dist-dir> <skfemx wheel> [extra wheels...] [-- pytest args]
//
// Only NumPy, micropip and pytest are loaded (skfemx's runtime dependency is
// NumPy alone); tests that need SciPy or scikit-fem are skipped. Pass a
// scikit-fem wheel as an extra wheel to run them too: SciPy is then loaded
// from the Pyodide distribution.
//
// <pyodide-dist-dir> is an extracted Pyodide release (pyodide-<ver>.tar.bz2
// from github.com/pyodide/pyodide/releases), so no CDN access is needed.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const argv = process.argv.slice(2);
const dd = argv.indexOf("--");
const [dist, ...wheels] = dd < 0 ? argv : argv.slice(0, dd);
const pytestArgs = dd < 0 ? [] : argv.slice(dd + 1);
if (!dist || !wheels.length) {
  console.error("usage: node pyodide_test.mjs <pyodide-dist-dir> <wheel> [wheels...]");
  process.exit(2);
}
const indexURL = resolve(dist) + "/";
const { loadPyodide } = await import(pathToFileURL(join(indexURL, "pyodide.mjs")).href);
const py = await loadPyodide({ indexURL, stdout: (s) => console.log(s), stderr: (s) => console.error(s) });
const pkgs = ["numpy", "micropip", "pytest"];
if (wheels.some((w) => /scikit_fem|meshio/.test(basename(w)))) pkgs.push("scipy");
await py.loadPackage(pkgs, { messageCallback: () => {} });

py.FS.mkdirTree("/wheels");
for (const w of wheels) py.FS.writeFile("/wheels/" + basename(w), readFileSync(w));
await py.runPythonAsync(`
import micropip
for w in ${JSON.stringify(wheels.map((w) => "emfs:/wheels/" + basename(w)))}:
    await micropip.install(w, deps=False)
`);

const tests = join(dirname(fileURLToPath(import.meta.url)), "..", "tests");
// the tests and their data files (tests/data)
function copyTree(src, dst) {
  py.FS.mkdirTree(dst);
  for (const f of readdirSync(src)) {
    if (f === "__pycache__") continue;
    const p = join(src, f);
    if (statSync(p).isDirectory()) copyTree(p, dst + "/" + f);
    else py.FS.writeFile(dst + "/" + f, readFileSync(p));
  }
}
copyTree(tests, "/tests");
const rc = await py.runPythonAsync(`
import sys, platform, pytest, skfemx, numpy
print("Python", sys.version.split()[0], "on", sys.platform, "| numpy", numpy.__version__,
      "| skfemx rayon:", skfemx._core.parallel_enabled())
pytest.main(["-q", "-p", "no:cacheprovider", "/tests", *${JSON.stringify(pytestArgs)}])
`);
process.exit(Number(rc));
