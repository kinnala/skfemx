// Run the skfemx test suite inside Pyodide under Node.
//
//   node scripts/pyodide_test.mjs <pyodide-dist-dir> <skfemx wheel> [extra wheels...]
//
// <pyodide-dist-dir> is an extracted Pyodide release (pyodide-<ver>.tar.bz2
// from github.com/pyodide/pyodide/releases), so no CDN access is needed.
import { readFileSync, readdirSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [dist, ...wheels] = process.argv.slice(2);
if (!dist || !wheels.length) {
  console.error("usage: node pyodide_test.mjs <pyodide-dist-dir> <wheel> [wheels...]");
  process.exit(2);
}
const indexURL = resolve(dist) + "/";
const { loadPyodide } = await import(pathToFileURL(join(indexURL, "pyodide.mjs")).href);
const py = await loadPyodide({ indexURL, stdout: (s) => console.log(s), stderr: (s) => console.error(s) });
await py.loadPackage(["numpy", "scipy", "micropip", "pytest"], { messageCallback: () => {} });

py.FS.mkdirTree("/wheels");
for (const w of wheels) py.FS.writeFile("/wheels/" + basename(w), readFileSync(w));
await py.runPythonAsync(`
import micropip
for w in ${JSON.stringify(wheels.map((w) => "emfs:/wheels/" + basename(w)))}:
    await micropip.install(w, deps=False)
`);

const tests = join(dirname(fileURLToPath(import.meta.url)), "..", "tests");
py.FS.mkdirTree("/tests");
for (const f of readdirSync(tests).filter((f) => f.endsWith(".py"))) {
  py.FS.writeFile("/tests/" + f, readFileSync(join(tests, f)));
}
const rc = await py.runPythonAsync(`
import sys, platform, pytest, skfemx, numpy
print("Python", sys.version.split()[0], "on", sys.platform, "| numpy", numpy.__version__,
      "| skfemx rayon:", skfemx._core.parallel_enabled())
pytest.main(["-q", "-p", "no:cacheprovider", "/tests"])
`);
process.exit(Number(rc));
