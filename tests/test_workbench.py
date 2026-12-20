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


def _split_cells(text):
    """index.html's splitCells: "# %% geometry" / "# %% analysis" lines split a
    script into the Geometry and Analysis tabs."""
    marks = list(re.finditer(r"^# %%[ \t]*(geometry|analysis)\b.*$", text, re.M))
    if not any(m.group(1) == "geometry" for m in marks):
        return "", text
    out = {"geometry": "", "analysis": ""}
    for i, m in enumerate(marks):
        to = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out[m.group(1)] += text[min(m.end() + 1, to):to]
    head = text[:marks[0].start()]
    if head.strip():
        out["geometry"] = head + out["geometry"]
    return out["geometry"], out["analysis"]


@pytest.mark.parametrize("name", [f for f in _examples() if "cad" in f])
def test_cad_example_in_two_tabs(helper, name):
    pytest.importorskip("skfemx.cad")
    code = open(os.path.join(WB, "examples", name), encoding="utf-8").read()
    geometry, analysis = _split_cells(code)
    assert "skfemx.cad" in geometry and "# %%" not in geometry + analysis
    res = json.loads(helper["_viz_run"](analysis, geometry))
    assert res["error"] is None, res["error"]
    cad = [it for it in res["items"] if it.get("cad")]
    assert cad and all(it["mesh"] in ("Shape", "Assembly") for it in cad)
    for it in cad:
        payload = json.loads(helper["_viz_payload"](it["id"], -1))
        assert payload["data"]["meta"]["cad"] and payload["data"]["meta"]["labels"]
    # the Geometry tab alone
    res = json.loads(helper["_viz_run"]("", geometry))
    assert res["error"] is None and any(it.get("cad") for it in res["items"])


def test_errors_name_their_tab(helper):
    pytest.importorskip("skfemx.cad")
    res = json.loads(helper["_viz_run"]("print(part)\n", "from skfemx.cad import *\n\npart = box(-1)\n"))
    assert res["errtab"] == "geometry" and res["errline"] == 3
    res = json.loads(helper["_viz_run"]("x = 1\nx.nope\n", "from skfemx.cad import *\npart = box(1)\n"))
    assert res["errtab"] == "analysis" and res["errline"] == 2


def test_split_cells():
    assert _split_cells("x = 1\n") == ("", "x = 1\n")
    g, a = _split_cells("# label: x\n# %% geometry\na = 1\n# %% analysis\nb = a\n")
    assert g == "# label: x\na = 1\n" and a == "b = a\n"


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


def test_mesh_button(helper):
    pytest.importorskip("skfemx.cad")
    from skfemx import _core
    if not hasattr(_core, "cad_mesh"):
        pytest.skip("built without the cad feature")
    geometry = "from skfemx.cad import *\npart = extrude(rect(60, 40), 8, name='plate')\n" \
               "asm = assembly(a=box((1, 1, 1), name='a'), b=box((1, 1, 1), origin=(1, 0, 0), name='b'))\n"
    res = json.loads(helper["_viz_run"]("", geometry))
    items = {it["label"]: it for it in res["items"]}
    assert items["part"]["h"] == 4.8 and items["asm"]["h"] > 0
    out = json.loads(helper["_viz_mesh"](items["part"]["id"], 8, 1))
    it = out["item"]
    assert it["preview"] and it["label"] == "part.mesh(h=8)" and out["code"] == "m = part.mesh(h=8)"
    assert it["report"]["elements"] == it["nelements"] > 0
    assert it["fields"] == ["smallest dihedral angle (element values)"]
    payload = json.loads(helper["_viz_payload"](it["id"], -1))
    assert payload["data"]["fields"][0]["name"].startswith("smallest dihedral angle")
    out = json.loads(helper["_viz_mesh"](items["asm"]["id"], 0.4, 2))
    assert out["item"]["mesh"] == "MeshTet2" and "part (element values)" in out["item"]["fields"]
    assert "Jacobian ratio" in out["text"]
    # a mesh made by the script carries its report too
    res = json.loads(helper["_viz_run"]("m = part.mesh(h=8)\n", geometry))
    mesh_items = [it for it in res["items"] if it["mesh"] == "MeshTet1"]
    assert mesh_items and mesh_items[0]["report"]["elements"] > 0
    out = json.loads(helper["_viz_mesh"](items["part"]["id"], -1, 1))   # bad h: the default
    assert out["item"]["label"] == "part.mesh(h=4.8)"

