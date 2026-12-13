"""Run scikit-fem's documentation examples with skfemx (import swap only).

    python scripts/probe_examples.py SKFEM_REPO/docs/examples [--json out.json] [ex03 ex15 ...]

Each example is copied with ``skfem`` replaced by ``skfemx`` in its import
statements only, and run in a subprocess (``__name__ != "__main__"``, so the
plotting sections are skipped) with a time limit. The report lists the
examples that run and the first error of each one that does not.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

IMPORT = re.compile(r"^(\s*)(from|import)\s+skfem\b", re.M)

RUNNER = """
import runpy, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, {dir!r})
runpy.run_path({path!r}, run_name="probe")
"""


def swap(src):
    # `from skfem.x import y` -> `from skfemx.x import y`; `import skfem` -> `import skfemx as skfem`
    src = IMPORT.sub(lambda m: f"{m.group(1)}{m.group(2)} skfemx", src)
    return re.sub(r"^(\s*)import skfemx\s*$", r"\1import skfemx as skfem", src, flags=re.M)


def run(path, timeout):
    # next to the original: examples load meshes relative to ``__file__``
    dst = path.parent / f"_probe_{path.name}"
    dst.write_text(swap(path.read_text()))
    code = RUNNER.format(dir=str(path.parent), path=str(dst))
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=path.parent, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timeout ({timeout} s)"
    finally:
        dst.unlink()
    if r.returncode == 0:
        return True, ""
    lines = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
    return False, lines[-1] if lines else f"exit code {r.returncode}"


def main():
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        del args[i:i + 2]
    folder = Path(args[0])
    names = set(args[1:])
    results = {}
    for p in sorted(folder.glob("ex*.py")):
        if names and p.stem not in names:
            continue
        ok, msg = run(p, 300)
        results[p.stem] = msg if not ok else "ok"
        print(f"{p.stem}: {'ok' if ok else msg}", flush=True)
    n = sum(v == "ok" for v in results.values())
    print(f"{n}/{len(results)} examples run")
    if out:
        Path(out).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
