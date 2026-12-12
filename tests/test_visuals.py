"""Visualization data (``skfemx.visuals.data``) and the web viewer."""
import base64
import json

import numpy as np
import pytest

import skfemx as X
from skfemx.visuals import data as vdata
from skfemx.visuals.web import WebPlot, draw, plot, plot3, viewer_js


def _dec(s, dtype="<f4"):
    return np.frombuffer(base64.b64decode(s), dtype)


def _meshes():
    return {
        "tri": X.MeshTri().refined(2),
        "quad": X.MeshQuad().refined(2),
        "tet": X.MeshTet().refined(1),
        "hex": X.MeshHex().refined(1),
    }


ELEMS = {"tri": X.ElementTriP2, "quad": X.ElementQuad2,
         "tet": X.ElementTetP2, "hex": X.ElementHex2}


def f(x):
    return 1.0 + x[0] ** 2 - x[0] * x[1] + (x[2] if len(x) > 2 else 0.0)


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
def test_payload_shapes(kind):
    m = _meshes()[kind]
    b = X.Basis(m, ELEMS[kind]())
    vd = vdata.sample(b, f(b.doflocs))
    d = vd.to_dict()
    assert d["version"] == 1
    for k in ("points", "cells", "edges", "weld", "fields", "meta"):
        assert k in d
    pts = _dec(d["points"]).reshape(-1, m.dim())
    assert pts.shape[0] == vd.npoints == vd.nloc * m.nelements
    assert vd.ncells == vd.nsub * m.nelements
    assert vd.weld.max() < vd.npoints
    assert len(d["fields"]) == 1
    json.dumps(d)  # serializable


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
def test_p2_values_exact(kind):
    # a quadratic is reproduced exactly by P2/Q2 at every sample point
    m = _meshes()[kind]
    b = X.Basis(m, ELEMS[kind]())
    vd = vdata.sample(b, f(b.doflocs), nrefs=2)
    v = vd.point_data[vd.fields[0]]
    assert np.allclose(v, f(vd.points.T), atol=1e-12)


def test_gradient_field():
    m = X.MeshTri().refined(2)
    b = X.Basis(m, X.ElementTriP2())
    vd = vdata.sample(b, {"u": (f(b.doflocs), lambda w: w.grad)})
    g = vd.point_data["u"]
    x, y = vd.points.T
    assert g.shape == (vd.npoints, 2)
    assert np.allclose(g[:, 0], 2 * x - y, atol=1e-10)
    assert np.allclose(g[:, 1], -x, atol=1e-10)


def test_vertex_and_element_values():
    m = X.MeshQuad().refined(2)
    vd = vdata.sample(m, m.p[0])
    assert np.allclose(vd.point_data[vd.fields[0]], vd.points[:, 0])
    vd = vdata.sample(m, np.arange(m.nelements, dtype=float))
    v = vd.point_data[vd.fields[0]].reshape(m.nelements, vd.nloc)
    assert np.allclose(v, np.arange(m.nelements)[:, None])


def test_plot_save_and_fragment(tmp_path):
    m = X.MeshTri().refined(2)
    b = X.Basis(m, X.ElementTriP1())
    p = plot(b, m.p[0] * m.p[1], cmap="viridis")
    assert isinstance(p, WebPlot)
    path = tmp_path / "p.html"
    p.save(str(path))
    html = path.read_text()
    assert "SkfemViewer" in html and "<html" in html.lower()
    assert "SkfemViewer" in p._repr_html_()
    assert json.loads(p.to_json())["options"]["cmap"] == "viridis"
    assert "SkfemViewer" in viewer_js()


def test_plot3_and_draw():
    m = X.MeshTri().refined(1)
    assert isinstance(plot3(m, m.p[0]), WebPlot)
    assert isinstance(draw(m), WebPlot)
    assert isinstance(draw(X.MeshTet()), WebPlot)


def test_tags_plotting():
    m = X.MeshTri().refined(2).with_defaults().with_subdomains(
        {"left": lambda x: x[0] < 0.5})
    fm, y = m.boundary_tags()
    assert fm.nelements == len(y) == len(m.boundary_facets())
    p = plot(fm, y)
    assert len(p.payload["fields"]) == 1
    mm, z = m.subdomain_tags()
    assert len(z) == m.nelements
    assert isinstance(plot(mm, z), WebPlot)


def test_conveniences():
    m = X.MeshTri().refined(1)
    b = X.Basis(m, X.ElementTriP1())
    assert isinstance(m.draw(), WebPlot)
    assert isinstance(m.plot(m.p[0]), WebPlot)
    assert isinstance(b.plot(m.p[0]), WebPlot)
    assert isinstance(b.plot3(m.p[0]), WebPlot)
    assert isinstance(b.draw(), WebPlot)
    assert isinstance(b.sample(m.p[0]), vdata.VisData)


def test_show_hook():
    import skfemx.visuals.web as web
    seen = []
    old = web._show_hook
    web._show_hook = seen.append
    try:
        p = draw(X.MeshTri())
        p.show()
    finally:
        web._show_hook = old
    assert seen == [p]


def test_vis_to_mesh_and_save(tmp_path):
    m = X.MeshTri().refined(1)
    b = X.Basis(m, X.ElementTriP2())
    vd = vdata.sample(b, f(b.doflocs))
    vm = vd.to_mesh()
    assert vm.nelements == vd.ncells
    vd.save(str(tmp_path / "v.vtu"))
    m2 = X.Mesh.load(str(tmp_path / "v.vtu"))
    assert m2.nelements == vd.ncells


@pytest.mark.parametrize("kind", ["tri", "quad", "tet", "hex"])
def test_parity_with_skfem(kind):
    sdata = pytest.importorskip("skfem.visuals.data")
    import skfem as S
    m = _meshes()[kind]
    sm = getattr(S, type(m).__name__)(m.p, m.t, sort_t=False) \
        if kind == "tri" else getattr(S, type(m).__name__)(m.p, m.t)
    xb = X.Basis(m, ELEMS[kind]())
    sb = S.Basis(sm, getattr(S, ELEMS[kind].__name__)())
    a = vdata.sample(xb, f(xb.doflocs)).to_dict()
    c = sdata.sample(sb, f(sb.doflocs)).to_dict()
    assert a.keys() == c.keys()
    for k in a:
        if k in ("fields", "meta"):
            continue
        if k == "points":
            assert np.allclose(_dec(a[k]), _dec(c[k]), atol=1e-6)
        else:
            assert a[k] == c[k], k
    for fa, fc in zip(a["fields"], c["fields"]):
        assert fa["shape"] == fc["shape"]
        assert np.allclose(_dec(fa["data"]), _dec(fc["data"]), atol=1e-5)
