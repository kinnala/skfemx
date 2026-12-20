// End-to-end test of a built Workbench in headless Chromium (Playwright).
//
//   node web/workbench/e2e.mjs <built-dir> <pyodide-dist-dir> [scikit-fem wheel]
//
// Serves <built-dir> (from build.py) and an extracted Pyodide release locally,
// boots the Workbench, runs every built-in example and checks the output, the
// plot menu, the viewer and the files the examples write. With a scikit-fem
// wheel, also runs a script that imports skfem (installed on demand).
// Prints the bytes downloaded until Python is ready.
import { createServer } from "node:http";
import { createReadStream, existsSync, statSync } from "node:fs";
import { basename, extname, join, resolve } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const [built, pyodideDir, skfemWheel] = process.argv.slice(2);
if (!built || !pyodideDir) {
  console.error("usage: node e2e.mjs <built-dir> <pyodide-dist-dir> [scikit-fem wheel]");
  process.exit(2);
}
const MIME = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".wasm": "application/wasm", ".zip": "application/zip", ".whl": "application/zip", ".tar": "application/x-tar" };
const roots = [["/pyodide/", resolve(pyodideDir)], ["/extra/", skfemWheel ? resolve(skfemWheel, "..") : null], ["/", resolve(built)]];
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  for (const [prefix, dir] of roots) {
    if (!dir || !path.startsWith(prefix)) continue;
    let file = join(dir, path.slice(prefix.length) || "index.html");
    if (!file.startsWith(dir) || !existsSync(file) || statSync(file).isDirectory()) break;
    res.writeHead(200, { "Content-Type": MIME[extname(file)] || "application/octet-stream", "Content-Length": statSync(file).size });
    createReadStream(file).pipe(res);
    return;
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;
let url = `${base}/?pyodide=${encodeURIComponent(base + "/pyodide/")}`;
if (skfemWheel) url += `&skfem=${encodeURIComponent(base + "/extra/" + basename(skfemWheel))}`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
let bytes = 0, ready = false, failed = 0;
const fetched = [];
page.on("response", async (r) => {
  if (ready) return;
  try { const b = await r.body(); bytes += b.length; fetched.push([new URL(r.url()).pathname, b.length]); } catch (e) { /* redirects */ }
});
page.on("pageerror", (e) => { console.error("page error:", e.message); failed++; });
await page.addInitScript(() => localStorage.clear());
await page.goto(url);

const consoleText = () => page.$eval("#console", (e) => e.textContent);
async function waitIdle(timeout = 240000) {
  await page.waitForFunction(() => {
    const s = document.querySelector("#status").dataset.state;
    return s === "ready" || s === "error";
  }, null, { timeout });
  const st = await page.$eval("#status", (e) => e.dataset.state);
  if (st === "error") throw new Error("status: error; console:\n" + await consoleText());
}
const t0 = Date.now();
await waitIdle();
if (process.env.E2E_MEASURE_ONLY) { ready = true; console.log(`downloaded ${(bytes / 1e6).toFixed(1)} MB until ready`);
  for (const [p, n] of fetched.filter(([, n]) => n > 100000).sort((a, b) => b[1] - a[1])) console.log(`   ${(n / 1e6).toFixed(2)} MB  ${p}`);
  await browser.close(); server.close(); process.exit(0); }
await page.waitForFunction(() => /Finished|Failed/.test(document.querySelector("#console").textContent), null, { timeout: 120000 });
ready = true;
console.log(`ready + starter run in ${((Date.now() - t0) / 1000).toFixed(1)} s; downloaded ${(bytes / 2 ** 20).toFixed(2)} MiB (${(bytes / 1e6).toFixed(1)} MB) until then`);
for (const [p, n] of fetched.filter(([, n]) => n > 100000).sort((a, b) => b[1] - a[1])) console.log(`   ${(n / 2 ** 20).toFixed(2)} MiB  ${p}`);

function check(cond, msg) { if (!cond) { console.error("FAIL:", msg); failed++; } else console.log("ok:", msg); }
check(/Finished/.test(await consoleText()), "starter script runs");

async function run(code, label) {
  await page.$eval("#code", (ta, c) => { ta.value = c; ta.dispatchEvent(new Event("input", { bubbles: true })); }, code);
  await page.click("#runBtn");
  await page.waitForFunction(() => /(Finished|Failed) in/.test(document.querySelector("#console").textContent), null, { timeout: 240000 });
  await waitIdle();
  const out = await consoleText();
  check(/Finished in/.test(out) && !/Traceback/.test(out), `${label} runs` + (/Traceback/.test(out) ? "\n" + out : ""));
  return out;
}
const examples = await page.evaluate(() => EXAMPLES.map((e) => ({ id: e.id, label: e.label, code: e.code })));
check(examples.length >= 6, `${examples.length} examples`);
for (const ex of examples) {
  const out = await run(ex.code, `example ${ex.id}`);
  const opts = await page.$$eval("#dataSel option", (o) => o.map((x) => x.textContent));
  check(opts.length > 0 && !/No mesh/.test(opts[0]), `example ${ex.id}: plot menu (${opts.length} items)`);
  await page.waitForFunction(() => !document.querySelector("#viewerHost").hidden, null, { timeout: 60000 });
  check(true, `example ${ex.id}: viewer shows a plot`);
  if (/plate/.test(ex.id)) {
    const chips = await page.$$eval(".chip.out", (c) => c.map((x) => x.textContent));
    check(chips.some((c) => /plate\.vtu/.test(c)), "plate.vtu listed for download");
    check(opts.some((o) => /displacement/.test(o)), "plot displayed with .show() is in the menu");
  }
  if (/gmsh_materials/.test(ex.id)) check(/read back: <MeshTet1/.test(out), "VTU written and read back");
}
if (skfemWheel) {
  await run(`import numpy as np
from skfem import *
from skfem.helpers import dot, grad
m = MeshTri().refined(3)
basis = Basis(m, ElementTriP2())
A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
b = LinearForm(lambda v, w: 1.0 * v).assemble(basis)
x = solve(*condense(A, b, D=basis.get_dofs()))
print("skfem", x.max())
`, "scikit-fem script (installed on demand)");
  const opts = await page.$$eval("#dataSel option", (o) => o.map((x) => x.textContent));
  check(opts.some((o) => /field/.test(o)), "scikit-fem solution is plottable");
}
// CAD: an example with "# %% geometry" / "# %% analysis" cells fills both tabs
{
  const cadEx = examples.find((e) => /cad_bracket|bracket/.test(e.id));
  check(!!cadEx, "a CAD example is built in");
  if (cadEx) {
    await page.$eval("#console", (e) => { e.textContent = ""; });
    await page.selectOption("#exSel", cadEx.id);
    await page.waitForFunction(() => /(Finished|Failed) in/.test(document.querySelector("#console").textContent), null, { timeout: 240000 });
    await waitIdle();
    let out = await consoleText();
    check(/Geometry \+ Analysis/.test(out) && /Finished in/.test(out) && !/Traceback/.test(out),
      "CAD example runs Geometry then Analysis" + (/Traceback/.test(out) ? "\n" + out : ""));
    check(/volume 18276\.0016/.test(out), "the Analysis script sees the Geometry script's part");
    check(await page.$eval("#tab-analysis", (b) => b.getAttribute("aria-selected") === "true"), "Analysis tab is active");
    check(!(await page.$eval("#geomDot", (d) => d.hidden)), "Geometry tab is marked as holding a script");
    const chips = await page.$$eval(".chip.out", (c) => c.map((x) => x.textContent));
    check(chips.some((c) => /bracket\.step/.test(c)), "bracket.step listed for download");
    await page.click("#tab-geometry");
    const geom = await page.$eval("#code", (ta) => ta.value);
    check(/from skfemx\.cad import/.test(geom) && !/# %%/.test(geom), "Geometry tab holds the geometry cell");
    await page.$eval("#console", (e) => { e.textContent = ""; });
    await page.click("#runBtn");
    await page.waitForFunction(() => /(Finished|Failed) in/.test(document.querySelector("#console").textContent), null, { timeout: 240000 });
    await waitIdle();
    out = await consoleText();
    check(/Run \d+ · Geometry\n/.test(out) && /Finished in/.test(out), "Run in the Geometry tab runs the geometry alone");
    const opts = await page.$$eval("#dataSel option", (o) => o.map((x) => x.textContent));
    check(opts.some((o) => /part · Shape, 8 faces/.test(o)), "the part is in the plot menu");
    await page.waitForFunction(() => !document.querySelector("#viewerHost").hidden, null, { timeout: 60000 });
    // click the part: the face's name goes into the script at the cursor
    await page.$eval("#code", (ta) => { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); });
    const box = await page.$eval("#viewerHost", (e) => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; });
    let picked = false;
    for (const [fx, fy] of [[0.3, 0.5], [0.7, 0.5], [0.5, 0.35], [0.5, 0.65], [0.4, 0.6]]) {
      await page.mouse.click(box[0] + fx * box[2], box[1] + fy * box[3]);
      await page.waitForTimeout(150);
      if (/Picked face/.test(await consoleText())) { picked = true; break; }
    }
    check(picked, "clicking a face reports its names");
    const after = await page.$eval("#code", (ta) => ta.value);
    check(picked && /'(plate|bore|round)\.[a-z_0-9]+'$/.test(after.trimEnd()), "and inserts the name at the cursor");
    // an error in the Geometry tab is shown there
    await page.click("#tab-analysis");
    await page.$eval("#console", (e) => { e.textContent = ""; });
    await page.click("#tab-geometry");
    await page.$eval("#code", (ta) => { ta.value = "from skfemx.cad import *\npart = box(-1)\n"; ta.dispatchEvent(new Event("input", { bubbles: true })); });
    await page.click("#tab-analysis");
    await page.click("#runBtn");
    await page.waitForFunction(() => /(Finished|Failed) in/.test(document.querySelector("#console").textContent), null, { timeout: 240000 });
    await waitIdle();
    check(await page.$eval("#tab-geometry", (b) => b.getAttribute("aria-selected") === "true"), "a Geometry error switches to the Geometry tab");
    check(!(await page.$eval("#errBand", (b) => b.hidden)), "and marks the line");
    await page.screenshot({ path: join(resolve(built), "..", "workbench-cad-e2e.png") });
  }
}
await page.screenshot({ path: join(resolve(built), "..", "workbench-e2e.png") });
await browser.close();
server.close();
console.log(failed ? `${failed} failure(s)` : "all checks passed");
process.exit(failed ? 1 : 0);
