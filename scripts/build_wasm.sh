#!/usr/bin/env bash
# Build the Pyodide (PEP 783 "pyemscripten") wheel of skfemx.
#
#   scripts/build_wasm.sh [PYODIDE_VERSION]      (default 314.0.8)
#
# Toolchain versions (Python, Emscripten, Rust) are read from pyodide-build's
# cross-build environment, so they always match the targeted Pyodide ABI.
# Needs network access to: github.com (xbuildenv release asset),
# storage.googleapis.com (emsdk), static.rust-lang.org (rustup), PyPI.
# Rayon is compiled out automatically for target_os = "emscripten".
set -euo pipefail
VERSION="${1:-314.0.8}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${SKFEMX_WASM_WORK:-$ROOT/.wasm}"
OUT="${SKFEMX_WASM_OUT:-$ROOT/dist-wasm}"
mkdir -p "$WORK" "$OUT"

command -v uv >/dev/null || python3 -m pip install --user uv
PYVER=3.14   # Pyodide 314.x; checked against the xbuildenv below
[ -x "$WORK/venv/bin/pyodide" ] || {
  uv python install "$PYVER"
  uv venv -q -p "$PYVER" "$WORK/venv"
  VIRTUAL_ENV="$WORK/venv" uv pip install -q pyodide-build
}
PYODIDE="$WORK/venv/bin/pyodide"

# cross-build environment: the GitHub release asset (no pyodide.github.io needed)
XB="$WORK/xbuildenv-$VERSION.tar.bz2"
[ -f "$XB" ] || curl -sSfL -o "$XB" "https://github.com/pyodide/pyodide/releases/download/$VERSION/xbuildenv-$VERSION.tar.bz2"
"$PYODIDE" xbuildenv install --url "file://$XB" >/dev/null
want_py="$("$PYODIDE" config get python_version)"
case "$want_py" in "$PYVER"*) ;; *) echo "xbuildenv wants Python $want_py, venv has $PYVER" >&2; exit 1 ;; esac

EMSDK_DIR="$(dirname "$("$PYODIDE" config get emscripten_dir)")/.."
[ -x "$EMSDK_DIR/emsdk" ] || "$PYODIDE" xbuildenv install-emscripten >/dev/null
# shellcheck disable=SC1091
source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1

RUST="$("$PYODIDE" config get rust_toolchain)"
rustup toolchain install "$RUST" --profile minimal --target wasm32-unknown-emscripten >/dev/null
export RUSTUP_TOOLCHAIN="$RUST"

echo "Pyodide $VERSION · Python $want_py · Emscripten $(emcc --version | head -1 | awk '{print $NF}' | tr -d '()') · Rust $RUST"
cd "$ROOT"
"$PYODIDE" build -o "$OUT"
ls -1 "$OUT"/*.whl
