"""The Workbench (web/workbench): its examples, Python helper and build."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WB = os.path.join(ROOT, "web", "workbench")
pytestmark = pytest.mark.skipif(not os.path.isdir(WB) or sys.platform == "emscripten",
                                reason="needs a checkout with web/workbench")


def _examples():
    d = os.path.join(WB, "examples")
    return sorted(f for f in os.listdir(d) if f.endswith(".py")) if os.path.isdir(d) else []


@pytest.fixture
def helper(tmp_path, monkeypatch):
    """The Python helper embedded in index.html, working in tmp_path."""
    html = open(os.path.join(WB, "index.html"), encoding="utf-8").read()
    code = re.search(r'<script type="text/plain" id="py-helper">\n(.*?)</script>', html, re.S).group(1)
    shutil.copytree(os.path.join(WB, "examples"), tmp_path / "examples")
    monkeypatch.setenv("SKFEMX_WORKBENCH_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    ns = {"__file__": "viz_helper.py", "__name__": "viz_helper"}
    exec(compile(code, "viz_helper.py", "exec"), ns)
    import skfemx.visuals.web as web
    old = web._show_hook
    yield ns
    web._show_hook = old


@pytest.mark.parametrize("name", _examples())
def test_example(helper, name):
    code = open(os.path.join(WB, "examples", name), encoding="utf-8").read()
    res = json.loads(helper["_viz_run"](code))
    assert res["error"] is None, res["error"]
    assert res["inspect_error"] is None
    assert res["items"], "nothing to plot"
    assert any(it["fields"] for it in res["items"])
    for it in res["items"]:
        payload = json.loads(helper["_viz_payload"](it["id"], -1))
        assert payload["data"]["version"] == 1
    if "gmsh" in name:
        assert any(o["name"].endswith(".vtu") for o in res["outputs"])


def test_helper_reports_errors(helper):
    res = json.loads(helper["_viz_run"]("x = 1\nraise ValueError('boom')\n"))
    assert "boom" in res["error"] and res["errline"] == 2


def test_build(tmp_path):
    # a stand-in wheel: build.py only embeds it
    whl = tmp_path / "skfemx-0.1.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("skfemx/__init__.py", "")
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(WB, "build.py"), "--wheel", str(whl), "--out", str(out)],
                   check=True, capture_output=True)
    wheels = json.loads((out / "wheels.json").read_text())
    assert list(wheels) == [whl.name]
    assert base64.b64decode(wheels[whl.name]) == whl.read_bytes()
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "/*@" not in html
    assert f'"bundle:{whl.name}"' in html
    assert "plate_with_hole.msh" in html
    # no SciPy, scikit-fem or meshio at startup: only numpy and micropip are loaded
    assert "loadPackage(['numpy', 'micropip']" in html
    out2 = tmp_path / "out2"
    subprocess.run([sys.executable, os.path.join(WB, "build.py"), "--wheel", str(whl), "--out", str(out2),
                    "--no-bundle"], check=True, capture_output=True)
    assert (out2 / whl.name).exists() and not (out2 / "wheels.json").exists()
    assert f'"{whl.name}"' in (out2 / "index.html").read_text(encoding="utf-8")
