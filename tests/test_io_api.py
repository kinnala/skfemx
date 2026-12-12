"""Mesh.load / Mesh.save and the skfemx.io dict API."""

import io
import os
import pathlib

import numpy as np
import pytest

import skfemx
from skfemx import Mesh, MeshQuad, MeshTet, MeshTri
from skfemx.io import gmsh as iogmsh, vtk as iovtk

DATA = pathlib.Path(__file__).parent / "data"


def test_sources():
    f = DATA / "tri_p1_v41_ascii.msh"
    ref = Mesh.load(f)
    for src in (str(f), f, f.read_bytes(), io.BytesIO(f.read_bytes()), open(f, "rb"),
                io.StringIO(f.read_text())):
        m = Mesh.load(src)
        assert np.array_equal(m.t, ref.t) and m.boundaries.keys() == ref.boundaries.keys()
    assert isinstance(MeshTri.load(f), MeshTri)


def test_save_targets(tmp_path):
    m = MeshQuad().refined(2).with_defaults()
    m.save(tmp_path / "a.vtu")
    m.save(str(tmp_path / "b.msh"))
    buf = io.BytesIO()
    iovtk.write(buf, m)
    assert Mesh.load(buf.getvalue()).nelements == m.nelements
    for name in ("a.vtu", "b.msh"):
        assert Mesh.load(tmp_path / name).boundaries.keys() == m.boundaries.keys()
    m.save(tmp_path / "c.msh2")
    assert b"2.2 0 8" in (tmp_path / "c.msh2").read_bytes()[:40]
    m.save(tmp_path / "d.msh", file_format="gmsh22", binary=True)
    assert b"2.2 1 8" in (tmp_path / "d.msh").read_bytes()[:40]
    m.save(tmp_path / "e.vtu", compression="zlib")
    assert b"vtkZLibDataCompressor" in (tmp_path / "e.vtu").read_bytes()[:300]
    with pytest.raises(NotImplementedError):
        m.save(tmp_path / "f.xdmf")
    with pytest.raises(NotImplementedError):
        m.save(tmp_path / "g.vtu", compression="lzma")


def test_load_options():
    f = DATA / "tet_p1_v41_ascii.msh"
    out = ["point_data", "cell_data", "points"]
    m = Mesh.load(f, out=out)
    assert out[0] == {} and out[1] == {} and out[2].shape == (m.nvertices, 3)
    m2 = Mesh.load(f, force_meshio_type="tetra")
    assert m2.nelements == m.nelements
    with pytest.raises(ValueError):
        Mesh.load(f, force_meshio_type="hexahedron")
    with pytest.raises(NotImplementedError):
        Mesh.load(f, force_meshio_type="wedge")
    with pytest.raises(NotImplementedError):
        Mesh.load(f, int_data_to_sets=True)
    with pytest.raises(TypeError):
        Mesh.load(f, foo=1)
    m3 = Mesh.load(f, ignore_interior_facets=True)
    assert "middle" in m.boundaries and len(m3.boundaries["middle"]) == 0
    assert np.array_equal(m3.boundaries["left"], m.boundaries["left"])
    assert m3.subdomains.keys() == m.subdomains.keys()


def test_dict_api_roundtrip(tmp_path):
    m = MeshTet().refined(1).with_defaults().with_subdomains({"a": lambda x: x[2] < 0.5})
    d = {"p": m.p, "t": m.t, "cell_type": "tet", "boundaries": m.boundaries, "subdomains": m.subdomains}
    for mod, name in ((iogmsh, "x.msh"), (iovtk, "x.vtu"), (iovtk, "x.vtk")):
        mod.write(tmp_path / name, d, point_data={"z": m.p[2]})
        r = mod.read(tmp_path / name)
        assert set(r) >= {"p", "t", "cell_type", "boundaries", "subdomains", "point_data", "cell_data"}
        assert r["cell_type"] == "tet" and np.array_equal(r["t"], m.t)
        assert r["boundaries"].keys() == m.boundaries.keys()
        assert np.array_equal(r["subdomains"]["a"], m.subdomains["a"])
        assert np.allclose(r["point_data"]["z"], m.p[2])
        mm = mod.load(tmp_path / name)
        assert isinstance(mm, MeshTet)


def test_loaded_mesh_is_usable():
    m = Mesh.load(DATA / "tri_p1_v22_bin.msh")
    basis = skfemx.Basis(m, skfemx.ElementTriP2())
    lap = skfemx.BilinearForm(lambda u, v, w: skfemx.helpers.dot(skfemx.helpers.grad(u), skfemx.helpers.grad(v)))
    one = skfemx.LinearForm(lambda v, w: 1.0 * v)
    D = basis.get_dofs({"left", "right", "top", "bottom"})
    x = skfemx.solve(*skfemx.condense(lap.assemble(basis), one.assemble(basis), D=D))
    assert 0.07 < x.max() < 0.08  # unit square, -Δu = 1
    # refinement keeps the file's tags
    r = m.refined(1)
    assert len(r.boundaries["left"]) == 2 * len(m.boundaries["left"])
    assert len(r.subdomains["left_half"]) == 4 * len(m.subdomains["left_half"])


@pytest.mark.skipif(os.sys.platform == "emscripten", reason="no subprocesses in Pyodide")
def test_no_skfem_import_on_load(tmp_path):
    import subprocess
    import sys
    code = (
        "import sys, skfemx; m = skfemx.Mesh.load(sys.argv[1]); m.save(sys.argv[2]);"
        "skfemx.Mesh.load(sys.argv[2]);"
        "bad = [k for k in ('skfem', 'meshio', 'scipy') if k in sys.modules]; print(bad); assert not bad"
    )
    r = subprocess.run([sys.executable, "-c", code, str(DATA / "hex_p1_v41_bin.msh"), str(tmp_path / "h.vtu")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
