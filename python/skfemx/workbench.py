"""Serve a built skfemx Workbench locally.

    python -m skfemx.workbench [DIR] [--port 8000] [--no-browser] [--no-isolation]

``DIR`` is a folder written by ``web/workbench/build.py`` (default:
``dist-web/workbench`` in the current directory).  The Workbench runs skfemx
inside Pyodide in the browser; this command only serves its static files
over HTTP and opens the page.

The page is served cross-origin isolated (``Cross-Origin-Opener-Policy:
same-origin``, ``Cross-Origin-Embedder-Policy: credentialless``), which lets
Stop interrupt a running script, meshing included, and keep Python's state
(through a ``SharedArrayBuffer``). ``--no-isolation`` leaves the headers out;
Stop then restarts Python.
"""
import argparse
import functools
import http.server
import mimetypes
import os
import sys
import webbrowser

mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/zip", ".whl")


class _Handler(http.server.SimpleHTTPRequestHandler):
    isolate = True

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        if self.isolate:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m skfemx.workbench",
                                 description="Serve a built skfemx Workbench.")
    ap.add_argument("dir", nargs="?", default=os.path.join("dist-web", "workbench"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-isolation", action="store_true",
                    help="no COOP/COEP headers (Stop then restarts Python instead of interrupting it)")
    a = ap.parse_args(argv)
    if not os.path.isfile(os.path.join(a.dir, "index.html")):
        sys.exit(f"{a.dir}/index.html not found: build the Workbench first with\n"
                 "    python web/workbench/build.py\n"
                 "(in a checkout of skfemx, with a Pyodide wheel of skfemx in dist/).")
    handler = functools.partial(type("Handler", (_Handler,), {"isolate": not a.no_isolation}), directory=a.dir)
    with http.server.ThreadingHTTPServer((a.bind, a.port), handler) as srv:
        url = f"http://{a.bind}:{srv.server_address[1]}/"
        print(f"Serving {os.path.abspath(a.dir)} at {url} (Ctrl+C to stop)")
        if not a.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
