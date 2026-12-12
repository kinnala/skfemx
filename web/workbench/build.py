"""Build the skfemx Workbench into a static folder.

    python web/workbench/build.py [--wheel PATH] [--out DIR] [--no-bundle]

Writes ``index.html`` and ``wheels.json`` (the skfemx wheel for Pyodide,
base64-encoded, served as plain JSON: some static hosts refuse ``.whl``
downloads) into ``dist-web/workbench/``.  With ``--no-bundle`` the wheel is
copied next to ``index.html`` as a file instead (e.g. for GitHub Pages).

The wheel is a Pyodide 314 wheel (``cp314-cp314-pyemscripten_2026_0_wasm32``),
built e.g. with ``pyodide build`` (see the README); by default the newest such
wheel in ``dist/`` is used.  NumPy is loaded from the Pyodide distribution;
SciPy and scikit-fem are installed in the browser only if a script imports
scikit-fem.

Serve the folder over HTTP, e.g. ``python -m skfemx.workbench``.
"""
import argparse
import base64
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WHEEL_GLOB = "skfemx-*-cp314-cp314-pyemscripten_*_wasm32.whl"
MESH_EXTS = (".msh", ".vtk", ".vtu")


def find_wheel(path):
    if path:
        return path
    cands = []
    for d in ("dist", "target/wheels", "dist-wasm"):
        cands += glob.glob(os.path.join(ROOT, d, WHEEL_GLOB))
    if not cands:
        sys.exit("No skfemx Pyodide wheel found in dist/; build one (see README, "
                 "'Building for Pyodide') or pass --wheel PATH.")
    return max(cands, key=os.path.getmtime)


def examples():
    """[{id, label, code}] from examples/*.py and {path: text} of the mesh files."""
    out, files = [], {}
    d = os.path.join(HERE, "examples")
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if f.endswith(".py"):
            code = open(p, encoding="utf-8").read()
            first, rest = code.split("\n", 1)
            if not first.startswith("# label:"):
                sys.exit(f"{p}: the first line must be '# label: ...'")
            ident = os.path.splitext(f)[0].split("_", 1)[-1]
            out.append(dict(id=ident, label=first[len("# label:"):].strip(), code=rest))
        elif f.endswith(MESH_EXTS):
            with open(p, "rb") as fh:
                data = fh.read()
            try:
                files["examples/" + f] = data.decode("ascii")
            except UnicodeDecodeError:
                sys.exit(f"{p}: example mesh files must be ASCII")
    return out, files


def js(obj):
    # JSON inside a <script>: escape "</" so that no file can close the element
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wheel", help="the skfemx Pyodide wheel (default: newest in dist/)")
    ap.add_argument("--out", default=os.path.join(ROOT, "dist-web", "workbench"),
                    help="output folder (default: dist-web/workbench)")
    ap.add_argument("--no-bundle", action="store_true",
                    help="copy the wheel next to index.html instead of embedding it in wheels.json")
    a = ap.parse_args(argv)

    wheel = find_wheel(a.wheel)
    name = os.path.basename(wheel)
    with open(wheel, "rb") as fh:
        wdata = fh.read()
    os.makedirs(a.out, exist_ok=True)
    for stale in glob.glob(os.path.join(a.out, "*.whl")) + [os.path.join(a.out, "wheels.json")]:
        if os.path.exists(stale):
            os.remove(stale)

    if a.no_bundle:
        shutil.copyfile(wheel, os.path.join(a.out, name))
        spec = name
        payload = len(wdata)
    else:
        bundle = {name: base64.b64encode(wdata).decode("ascii")}
        text = json.dumps(bundle)
        with open(os.path.join(a.out, "wheels.json"), "w") as fh:
            fh.write(text)
        spec = "bundle:" + name
        payload = len(text)

    ex, files = examples()
    html = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
    # first-visit download, measured in Chromium (web/workbench/e2e.mjs): Pyodide 314.0.8 core
    # (pyodide.asm.wasm, pyodide.asm.mjs, python_stdlib.zip, lock file: 13.5 MB), NumPy (3.0 MB),
    # micropip + packaging (0.2 MB); plus wheels.json (or the wheel) and index.html
    startup = 16.8 + (payload + len(html.encode())) / 1e6
    subst = {
        "/*@SKFEMX_SPEC@*/'bundle:skfemx-0.1.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl'": js(spec),
        "/*@EXAMPLES@*/[]": js(ex),
        "/*@EXAMPLE_FILES@*/{}": js(files),
        "/*@STARTUP_MB@*/": f"{startup:.0f}",
    }
    for k, v in subst.items():
        if html.count(k) != 1:
            sys.exit(f"index.html: placeholder {k!r} not found exactly once")
        html = html.replace(k, v)
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html)

    print(f"wrote {a.out}")
    print(f"  index.html  {len(html.encode()):>9,} bytes  ({len(ex)} examples, {len(files)} mesh files)")
    if a.no_bundle:
        print(f"  {name}  {len(wdata):>9,} bytes")
    else:
        print(f"  wheels.json {payload:>9,} bytes  ({name}, {len(wdata):,} bytes)")


if __name__ == "__main__":
    main()
