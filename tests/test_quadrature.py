"""Quadrature-point data: arrays as form arguments, Field / QuadratureField,
expression fields, Functional.elemental and Basis.project."""

import numpy as np
import pytest

import skfemx as fx
from skfemx import fields as F
from skfemx.helpers import ddot, dot, eye, grad, mul, sym_grad, trace


def csr(A):
    return [np.asarray(a) for a in fx.evaluate(A).csr()]


def same(A, B):
    return all(np.array_equal(a, b) for a, b in zip(csr(A), csr(B)))


def close(A, B, tol=1e-13):
    a, b = fx.evaluate(A).toarray(), fx.evaluate(B).toarray()
    return np.abs(a - b).max() <= tol * np.abs(b).max()


@pytest.fixture
def basis():
    return fx.Basis(fx.MeshTri().refined(3), fx.ElementTriP2())


# ---------------------------------------------------- phase 1: arrays in forms

def test_numpy_coefficient_matches_form_language(basis):
    x = basis.global_coordinates()
    k = 1.0 + x[0] ** 2 * np.sin(x[1])
    a = fx.BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v)))
    b = fx.BilinearForm(lambda u, v, w: (1.0 + w.x[0] ** 2 * np.sin(w.x[1])) * dot(grad(u), grad(v)))
    assert close(a.assemble(basis, k=k), b.assemble(basis))
    # a QuadratureField works the same way
    assert same(a.assemble(basis, k=fx.QuadratureField(k, basis)), a.assemble(basis, k=k))


def test_vector_and_matrix_quadrature_data(basis):
    x = basis.global_coordinates()
    beta = np.stack([x[1], -x[0]])
    A = np.array([[1 + x[0], 0.5 * x[1]], [0.5 * x[1], 2 + 0 * x[0]]])
    assert A.shape == (2, 2, basis.nelems, basis.nqp)
    a1 = fx.BilinearForm(lambda u, v, w: dot(w.b, grad(u)) * v + dot(mul(w.A, grad(u)), grad(v)))
    a2 = fx.BilinearForm(lambda u, v, w: dot(fx.expr.stack([w.x[1], -w.x[0]]), grad(u)) * v
                         + dot(mul(fx.expr.stack([fx.expr.stack([1 + w.x[0], 0.5 * w.x[1]]),
                                                  fx.expr.stack([0.5 * w.x[1], 2.0 + 0 * w.x[0]])]), grad(u)), grad(v)))
    assert close(a1.assemble(basis, b=beta, A=A), a2.assemble(basis))
    # linear and functional forms too
    l1 = fx.LinearForm(lambda v, w: dot(w.b, grad(v)))
    l2 = fx.LinearForm(lambda v, w: w.x[1] * grad(v)[0] - w.x[0] * grad(v)[1])
    assert np.allclose(np.asarray(l1.assemble(basis, b=beta)), np.asarray(l2.assemble(basis)), atol=1e-15)
    f = fx.Functional(lambda w: trace(w.A))
    assert np.isclose(float(f.assemble(basis, A=A)), 3.5)


def test_shape_mismatch_raises(basis):
    a = fx.BilinearForm(lambda u, v, w: w.k * u * v)
    with pytest.raises(ValueError, match=r"\(nelems, nqp\) = \(128, 6\)"):
        fx.evaluate(a.assemble(basis, k=np.ones((128, 7))))
    with pytest.raises(ValueError, match="does not end with"):
        fx.QuadratureField(np.ones((128, 7)), basis)


def test_arrays_are_copied_at_assemble(basis):
    k = np.ones((basis.nelems, basis.nqp))
    a = fx.BilinearForm(lambda u, v, w: w.k * u * v)
    A = a.assemble(basis, k=k)
    k *= 2.0
    assert close(A, a.assemble(basis, k=np.ones_like(k)))
    x = np.ones(basis.N)
    L = fx.LinearForm(lambda v, w: w.u * v).assemble(basis, u=x)
    x[:] = 5.0
    assert np.allclose(np.asarray(L), np.asarray(fx.LinearForm(lambda v, w: v).assemble(basis)))


def test_cache_key_does_not_contain_values(basis):
    a = fx.BilinearForm(lambda u, v, w: w.k * u * v)
    for c in (1.0, 2.0):
        fx.evaluate(a.assemble(basis, k=c * np.ones((basis.nelems, basis.nqp))))
    assert len(a._cache) == 1


# ------------------------------------------------- phase 2: materialization

def test_field_shapes_and_values(basis):
    x = basis.project(lambda x: x[0] ** 2 + x[1])
    u = basis.interpolate(x)
    assert isinstance(u, fx.Field) and not isinstance(u, np.ndarray)
    assert u.shape == (128, 6) and u.grad.shape == (2, 128, 6)
    X = basis.global_coordinates()
    assert np.allclose(u.value, X[0] ** 2 + X[1], atol=1e-12)
    assert np.allclose(u.grad[0], 2 * X[0], atol=1e-10)
    # NumPy arithmetic materializes and returns plain arrays
    for r in (u + 1, np.sin(u), 2 * u, u.grad[0] * X[1], np.asarray(u) * u):
        assert type(r) is np.ndarray
    assert type(u.value + 1) is np.ndarray
    with pytest.raises(AttributeError, match="second derivatives"):
        u.hess
    with pytest.raises(AttributeError):
        fx.QuadratureField(np.zeros((128, 6)), basis).grad


def test_composite_and_vector_interpolate():
    b = fx.Basis(fx.MeshTri().refined(2), fx.ElementVector(fx.ElementTriP2()) * fx.ElementTriP1())
    x = np.sin(np.arange(b.N))
    u, p = b.interpolate(x)
    assert u.shape == (2, b.nelems, b.nqp) and u.grad.shape == (2, 2, b.nelems, b.nqp)
    assert p.shape == (b.nelems, b.nqp)
    # the tuple is accepted by forms as w.name (one entry per component)
    f1 = fx.Functional(lambda w: w.s[0][1] * w.s[1]).assemble(b, s=(u, p))
    f2 = fx.Functional(lambda w: w.s[0][1] * w.s[1]).assemble(b, s=x)
    assert float(f1) == float(f2)
    (xu, bu), (xp, bp) = b.split(x)
    assert np.allclose(bu.interpolate(xu).value, u.value, atol=1e-14)


skfem = None


def _skfem():
    pytest.importorskip("scipy.spatial")
    return pytest.importorskip("skfem")


@pytest.mark.parametrize("Ms, Es, n", [("MeshTri", "ElementTriP1", 3), ("MeshTri", "ElementTriP2", 2),
                                        ("MeshQuad", "ElementQuad2", 2), ("MeshTet", "ElementTetP2", 1),
                                        ("MeshHex", "ElementHex1", 2)])
def test_vs_skfem(Ms, Es, n):
    skfem = _skfem()
    from scipy.spatial import cKDTree
    ms = getattr(skfem, Ms)().refined(n)
    mr = getattr(fx, Ms)(ms.p, ms.t)
    for vec in (False, True):
        er, es = getattr(fx, Es)(), getattr(skfem, Es)()
        if vec:
            er, es = fx.ElementVector(er), skfem.ElementVector(es)
        br = fx.Basis(mr, er)
        bs = skfem.Basis(ms, es, quadrature=(br.X, br.W))
        ix = cKDTree(bs.doflocs.T).query(br.doflocs.T)[1]
        if vec:   # doflocs repeat per component: match the component too
            d = len(br.doflocs)
            ix = (ix // d) * d + np.arange(br.N) % d
        xs = np.sin(1.3 * np.arange(bs.N))
        us, ur = bs.interpolate(xs), br.interpolate(xs[ix])
        assert ur.shape == np.asarray(us).shape
        assert np.allclose(ur.value, np.asarray(us), atol=1e-13)
        assert np.allclose(ur.grad, us.grad, atol=1e-12)
    for name in ("global_coordinates", "mesh_parameters"):
        assert np.allclose(getattr(br, name)(), getattr(bs, name)(), atol=1e-14)
    assert np.allclose(br.dx, bs.dx, atol=1e-15)
    assert set(br.default_parameters()) == set(bs.default_parameters())
    # facets: match facets by their vertices and points by coordinates
    fr = fx.FacetBasis(mr, getattr(fx, Es)())
    fs = skfem.FacetBasis(ms, getattr(skfem, Es)(), quadrature=(fr.X, fr.W))
    gs = np.asarray(fs.global_coordinates())
    pos = {tuple(sorted(ms.facets[:, f])): i for i, f in enumerate(fs.find)}
    for f in range(fr.nelems):
        g = pos[tuple(sorted(mr.facets[:, fr._facet_list()[f]]))]
        d, j = cKDTree(gs[:, g].T).query(fr.global_coordinates()[:, f].T)
        assert d.max() < 1e-14
        assert np.allclose(fr.normals[:, f], fs.normals[:, g, j], atol=1e-14)
        assert np.allclose(fr.mesh_parameters()[f], np.asarray(fs.mesh_parameters())[g, j], atol=1e-14)
        assert np.allclose(fr.dx[f], fs.dx[g, j], atol=1e-15)
    assert set(fr.default_parameters()) == set(fs.default_parameters())


def test_basis_quantities(basis):
    assert np.isclose(basis.dx.sum(), 1.0)
    for q in (basis.global_coordinates(), basis.mesh_parameters(), basis.dx, basis.zero_w()):
        assert isinstance(q, fx.QuadratureField) and q.shape[-2:] == (basis.nelems, basis.nqp)
    assert np.all(basis.zero_w() == 0)
    fb = fx.FacetBasis(basis.mesh, fx.ElementTriP2())
    assert fb.normals.shape == (2, fb.nelems, fb.nqp)
    assert np.isclose(fb.dx.sum(), 4.0)


# ---------------------------------------- phase 3: expression fields, dispatch

def test_interpolate_dispatch(basis):
    x = np.arange(basis.N, dtype=float)
    assert basis.interpolate(x).is_dof_field
    assert basis.interpolate(list(x)).is_dof_field
    lazy = fx.LinearForm(lambda v, w: v).assemble(basis)
    assert basis.interpolate(lazy).is_dof_field
    e = basis.interpolate(lambda w: w.x[0])
    assert not e.is_dof_field and e.dofs is None
    with pytest.raises(TypeError, match="DOF vector"):
        basis.interpolate("u")
    with pytest.raises(TypeError, match="keyword"):
        basis.interpolate(x, u=1.0)
    with pytest.raises(ValueError, match="wrong size"):
        basis.interpolate(np.ones(3))


def test_one_dimensional_array_rule():
    b = fx.Basis(fx.MeshTri().refined(1), fx.ElementTriP1())     # N = 9
    f = fx.Functional(lambda w: w.a[0] + w.a[-1])
    # length N: a field (tiny mesh: N wins over the constant rule)
    assert isinstance(F.normalize_arg("a", np.ones(b.N), b), fx.Field)
    assert np.isclose(float(fx.Functional(lambda w: w.a).assemble(b, a=np.ones(9))), 1.0)
    # otherwise at most 9 entries: a constant vector
    assert np.isclose(float(f.assemble(b, a=np.array([1.0, 2.0, 4.0]))), 5.0)
    # else an error naming the length, N and the fix
    with pytest.raises(ValueError, match=r"length 12.*N=9.*other_basis.interpolate"):
        f.assemble(b, a=np.ones(12))
    with pytest.raises(ValueError, match="length 12"):
        b.interpolate(lambda w: w.a, a=np.ones(12))
    # interpolate(f, u=x): x is interpolated on the same basis
    x = np.arange(9.0)
    e = b.interpolate(lambda w: 2 * w.u, u=x)
    assert np.allclose(e.value, 2 * b.interpolate(x).value)


def _stress(lmbda, mu):
    return lambda w: lmbda * trace(sym_grad(w.u)) * eye(1.0, 2) + 2 * mu * sym_grad(w.u)


def test_expression_field_materialized_matches_numpy():
    b = fx.Basis(fx.MeshTri().refined(3), fx.ElementVector(fx.ElementTriP2()))
    x = np.sin(np.arange(b.N) * 0.7)
    sigma = b.interpolate(_stress(2.0, 0.5), u=x)
    assert sigma.shape == (2, 2, b.nelems, b.nqp)
    G = b.interpolate(x).grad
    E = 0.5 * (G + np.transpose(G, (1, 0, 2, 3)))
    ref = 2.0 * np.einsum("ii...", E) * np.eye(2)[:, :, None, None] + 2 * 0.5 * E
    assert np.abs(np.asarray(sigma) - ref).max() < 1e-14 * np.abs(ref).max() * 10
    assert "materialized" in repr(sigma) and "u" in repr(sigma)


def test_expression_field_inlined_bitwise_and_not_materialized():
    b = fx.Basis(fx.MeshTri().refined(3), fx.ElementVector(fx.ElementTriP2()))
    x = np.sin(np.arange(b.N) * 0.7)
    sigma = b.interpolate(_stress(2.0, 0.5), u=x)
    n0 = F.STATS["materialized"]
    r1 = fx.LinearForm(lambda v, w: ddot(w.sigma, sym_grad(v))).assemble(b, sigma=sigma)
    st = _stress(2.0, 0.5)
    r2 = fx.LinearForm(lambda v, w: ddot(st(w), sym_grad(v))).assemble(b, u=x)
    assert np.array_equal(np.asarray(r1), np.asarray(r2))
    a1 = fx.BilinearForm(lambda u, v, w: trace(w.sigma) * ddot(sym_grad(u), sym_grad(v))).assemble(b, sigma=sigma)
    a2 = fx.BilinearForm(lambda u, v, w: trace(st(w)) * ddot(sym_grad(u), sym_grad(v))).assemble(b, u=x)
    assert same(a1, a2)
    assert F.STATS["materialized"] == n0
    # nested: an expression of an expression
    tr = b.interpolate(lambda w: trace(w.s), s=sigma)
    assert np.allclose(np.asarray(tr), np.einsum("ii...", np.asarray(sigma)), atol=1e-13)


def test_expression_on_other_quadrature_raises():
    m = fx.MeshTri().refined(2)
    b2 = fx.Basis(m, fx.ElementTriP2())
    b1 = fx.Basis(m, fx.ElementTriP1())
    e = b2.interpolate(lambda w: w.x[0])
    with pytest.raises(ValueError, match="different quadrature"):
        fx.evaluate(fx.LinearForm(lambda v, w: w.e * v).assemble(b1, e=e))
    with pytest.raises(ValueError, match="different quadrature"):
        fx.evaluate(fx.LinearForm(lambda v, w: w.e * v).assemble(b1, e=e.value))
    # same quadrature, other element: inlined
    b1q = fx.Basis(m, fx.ElementTriP1(), intorder=b2.intorder)
    r = fx.LinearForm(lambda v, w: w.e * v).assemble(b1q, e=e)
    assert np.allclose(np.asarray(r), np.asarray(fx.LinearForm(lambda v, w: w.x[0] * v).assemble(b1q)))
    # DOF fields can be evaluated on any basis of the mesh
    u2 = b2.interpolate(b2.project(lambda x: x[0]))
    r = fx.LinearForm(lambda v, w: w.u * v).assemble(b1, u=u2)
    assert np.allclose(np.asarray(r), np.asarray(fx.LinearForm(lambda v, w: w.x[0] * v).assemble(b1)))


def test_expression_field_kinds_and_errors(basis):
    x = np.ones(basis.N)
    u = basis.interpolate(x)
    e = basis.interpolate(lambda w: w.u ** 2, u=x)
    assert u.is_dof_field and np.array_equal(u.dofs, x)
    assert repr(u) == f"Field(dofs on ElementTriP2(), N={basis.N})"
    assert repr(e) == "Field(expr shape=() of u on ElementTriP2(), not materialized)"
    with pytest.raises(AttributeError, match="expression Field.*project"):
        e.grad
    with pytest.raises(TypeError, match="expression Field"):
        fx.evaluate(fx.LinearForm(lambda v, w: dot(grad(w.e), grad(v))).assemble(basis, e=e))
    with pytest.raises(TypeError, match="no gradient"):
        fx.evaluate(fx.LinearForm(lambda v, w: dot(grad(w.k), grad(v))).assemble(basis, k=np.asarray(u)))
    nl = fx.NonlinearForm(lambda u, v, w: u * v)
    with pytest.raises(TypeError, match="DOF vector.*expression Field"):
        nl.assemble(basis, x=e)
    # a DOF Field is accepted as the unknown
    J1, _ = nl.assemble(basis, x=u)
    J2, _ = nl.assemble(basis, x=x)
    assert same(J1, J2)
    with pytest.raises(TypeError, match="form expressions"):
        fx.evaluate(fx.LinearForm(lambda v, w: u * v).assemble(basis))


def test_quadrature_field_from_field_keeps_gradient(basis):
    x = basis.project(lambda x: x[0] * x[1])
    q = basis.interpolate(x).value
    a = fx.LinearForm(lambda v, w: dot(grad(w.q), grad(v))).assemble(basis, q=q)
    b = fx.LinearForm(lambda v, w: dot(grad(w.q), grad(v))).assemble(basis, q=x)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError):    # materialized results are read-only
        q[0, 0] = 1.0


def test_elemental(basis):
    f = fx.Functional(lambda w: w.u ** 2 * w.x[0])
    x = np.sin(np.arange(basis.N))
    e = f.elemental(basis, u=x)
    assert e.shape == (basis.nelems,)
    assert np.isclose(e.sum(), float(f.assemble(basis, u=x)), rtol=1e-13)
    fb = fx.FacetBasis(basis.mesh, fx.ElementTriP2())
    assert np.isclose(fx.Functional(lambda w: 1.0 + 0 * w.x[0]).elemental(fb).sum(), 4.0)


# ------------------------------------------------------- phase 4: projection

def test_project_identity_p1():
    b = fx.Basis(fx.MeshTri().refined(3), fx.ElementTriP1())
    x = np.cos(np.arange(b.N))
    assert np.abs(b.project(b.interpolate(x)) - x).max() < 1e-12
    assert np.abs(b.project(b.interpolate(x).value) - x).max() < 1e-12
    assert np.allclose(b.project(2.0), 2.0)


def test_project_convergence_p2():
    errs = []
    for n in (3, 4, 5):
        b = fx.Basis(fx.MeshTri().refined(n), fx.ElementTriP2())
        x = b.project(lambda x: np.sin(np.pi * x[0]))
        e = fx.Functional(lambda w: (w.u - np.sin(np.pi * w.x[0])) ** 2).assemble(b, u=x)
        errs.append(np.sqrt(float(e)))
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert np.all(rates > 2.75) and rates[-1] > 2.9, rates


def test_project_numpy_callable_fallback():
    b = fx.Basis(fx.MeshTri().refined(3), fx.ElementTriP2())
    f = lambda x: np.where(x[0] > 0.5, 1.0, 0.0)          # not expressible in forms
    y = b.project(f)
    g = lambda x: x[0] ** 2
    assert np.abs(b.project(g) - b.project(lambda x: x[0] * x[0])).max() < 1e-12
    assert 0.4 < float(fx.Functional(lambda w: w.u).assemble(b, u=y)) < 0.6


def test_project_p2_field_onto_p1_and_stress_onto_vector():
    m = fx.MeshTri().refined(3)
    b2 = fx.Basis(m, fx.ElementTriP2())
    b1 = fx.Basis(m, fx.ElementTriP1())
    x2 = b2.project(lambda x: x[0] + 2 * x[1])
    x1 = b1.project(b2.interpolate(x2))
    assert np.abs(x1 - (b1.doflocs[0] + 2 * b1.doflocs[1])).max() < 1e-12
    # quadrature stresses (vector P2, intorder 4) onto a vector P1 basis
    bv = fx.Basis(m, fx.ElementVector(fx.ElementTriP2()))
    u = bv.project(lambda x: np.array([x[0], 0 * x[0]]))     # u = (x, 0): constant stress
    sigma = bv.interpolate(_stress(2.0, 0.5), u=u)
    bp = fx.Basis(m, fx.ElementVector(fx.ElementTriP1()))
    s0 = bp.project(bv.interpolate(lambda w: w.s[0], s=sigma))
    assert np.allclose(s0[0::2], 3.0) and np.allclose(s0[1::2], 0.0, atol=1e-12)
    s0 = bp.project(bv.interpolate(lambda w: w.s[0], s=sigma).value)
    assert np.allclose(s0[0::2], 3.0)


def test_project_wrong_quadrature_raises():
    m = fx.MeshTri().refined(2)
    b = fx.Basis(m, fx.ElementTriP1())
    other = fx.Basis(fx.MeshTri().refined(2), fx.ElementTriP1())
    with pytest.raises(ValueError, match="different quadrature"):
        b.project(other.mesh_parameters())
    with pytest.raises(ValueError, match="nelems, nqp"):
        b.project(np.ones((b.nelems, b.nqp + 1)))


def test_project_reuses_factorization():
    b = fx.Basis(fx.MeshTet().refined(2), fx.ElementTetP2())
    b.project(lambda x: x[0])
    s0 = fx._core.solver_stats()
    y = b.project(lambda x: x[1])
    assert fx._core.solver_stats() == s0                 # no analysis, no factorization
    assert np.abs(y - b.doflocs[1]).max() < 1e-12


def test_project_facet_basis():
    m = fx.MeshTri().refined(3)
    fb = fx.FacetBasis(m, fx.ElementTriP1())
    y = fb.project(lambda x: x[0] + x[1])
    D = np.asarray(fb.get_dofs())
    assert np.allclose(y[D], fb.doflocs[0][D] + fb.doflocs[1][D])
    I = np.setdiff1d(np.arange(fb.N), D)
    assert np.all(y[I] == 0)


def test_projection_function():
    b = fx.Basis(fx.MeshTri().refined(3), fx.ElementTriP1())
    with pytest.warns(DeprecationWarning):
        y = fx.projection(lambda x: x[0], b)
    assert np.abs(y - b.doflocs[0]).max() < 1e-12
    from skfemx.utils import projection
    b2 = fx.Basis(b.mesh, fx.ElementTriP2())
    b = fx.Basis(b.mesh, fx.ElementTriP1(), intorder=b2.intorder)
    with pytest.warns(DeprecationWarning):
        y2 = projection(y, b2, b)
    assert np.abs(y2 - b2.doflocs[0]).max() < 1e-12


def test_elastoplasticity_example():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).parent.parent / "examples" / "elastoplasticity.py"
    if not p.exists():
        pytest.skip("examples/ is not available (Pyodide test runs copy tests/ only)")
    spec = importlib.util.spec_from_file_location("elastoplasticity", p)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    for use_numpy in (False, True):
        c = ex.run(numpy=use_numpy, steps=6, n=2, verbose=False)
        ref = ex.analytic(c[:, 0])
        assert np.abs(c[:, 1] - ref).max() < 1e-8 * ref.max()
