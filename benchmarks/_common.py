"""Shared helpers for the benchmark scripts (CPython and Pyodide)."""
import platform
import sys
import time

IN_PYODIDE = sys.platform == "emscripten"


def best_of(f, reps):
    """Best wall time of `reps` calls of f() and the last result."""
    best, out = float("inf"), None
    for _ in range(max(1, reps)):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


def header(title):
    import numpy, scipy
    import skfemx
    where = "Pyodide (WebAssembly)" if IN_PYODIDE else f"{platform.system()} {platform.machine()}"
    try:
        par = skfemx._core.parallel_enabled()
    except Exception:
        par = False
    print(f"# {title}")
    print(f"# {where} | Python {platform.python_version()} | numpy {numpy.__version__} | scipy {scipy.__version__}"
          f" | skfemx threads: {'on' if par else 'off'}")


def ms(t):
    return f"{t * 1e3:8.1f}"
