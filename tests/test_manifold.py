"""Curves in 2D/3D and surfaces in 3D (gdim > tdim).

The first tests are scikit-fem's ``tests/test_manifold.py`` with the imports
replaced (and ``default_parameters()``/``get_dofs(nodes=...)``, which skfemx
does not have, replaced by functionals and explicit DOF indices); the
others add trusses, Laplace-Beltrami eigenvalues and source problems."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skfemx import (Basis, BilinearForm, ElementLineP0, ElementLineP1, ElementQuad1, ElementTriP1,
                    ElementTriP2, ElementVector, FacetBasis, Functional, LinearForm, MeshLine1, MeshQuad,
                    MeshTri, MeshTri2, condense, solve)
from skfemx.helpers import dot, grad


@Functional
def area(w):
    return 1. + 0. * w.x[0]


def test_default_mapping():
    m = MeshTri(np.array([[0., 1., 0.],
                          [0., 0., 1.],
                          [0., 0., 0.]]), np.array([[0], [1], [2]]))
    assert m.gdim() == 3 and m.dim() == 2
    assert MeshTri().gdim() == 2


def _rot():
    rot = np.array([[1., 0.], [0., np.cos(.3)], [0., np.sin(.3)]])
    return np.array([[np.cos(.5), -np.sin(.5), 0],
                     [np.sin(.5), np.cos(.5), 0],
                     [0, 0, 1]]) @ rot


@pytest.mark.parametrize(
    "m,e",
    [
        (MeshTri.init_sqsymmetric().refined(), ElementTriP1()),
        (MeshTri.init_sqsymmetric().refined(), ElementTriP2()),
        (MeshQuad.init_tensor(np.linspace(0, 1, 4),
                              np.linspace(0, 2, 3)), ElementQuad1()),
    ]
)
def test_rotated_plane(m, e):
    """A rotated planar 2D mesh in 3D reproduces the 2D results."""
    rot = _rot()
    m3 = type(m)(rot @ m.p, m.t)
    b2 = Basis(m, e)
    b3 = Basis(m3, e)

    laplace = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v)
    assert_allclose(laplace.assemble(b3).toarray(),
                    laplace.assemble(b2).toarray(), atol=1e-12)
    assert_allclose(float(area.assemble(b3)), float(area.assemble(b2)))

    # gradients are tangential
    x = np.random.default_rng(1).standard_normal(b3.N)
    gn = Functional(lambda w: dot(grad(w.u), w.n) ** 2).assemble(b3, u=b3.interpolate(x))
    assert float(gn) < 1e-24

    # boundary integrals
    fb2 = FacetBasis(m, e)
    fb3 = FacetBasis(m3, e)
    assert_allclose(float(area.assemble(fb3)), float(area.assemble(fb2)))
    # conormals are rotated normals
    assert_allclose(np.asarray(fb3.normals),
                    np.einsum('ij,j...->i...', rot, np.asarray(fb2.normals)),
                    atol=1e-12)


def test_rotation_invariant_solution():
    """Poisson in a rotated plane in 3D: the same solution as in 2D."""
    m = MeshTri.init_sqsymmetric().refined(3)
    m3 = MeshTri(_rot() @ m.p, m.t)
    sols = []
    for mesh in (m, m3):
        b = Basis(mesh, ElementTriP2())
        # the right-hand side through the 2D coordinates of the plane
        X = _rot().T @ np.asarray(b.doflocs) if mesh is m3 else np.asarray(b.doflocs)
        f = X[0] * X[1] + 1.0
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b)
        F = LinearForm(lambda v, w: w.f * v).assemble(b, f=b.interpolate(f))
        sols.append(solve(*condense(A, F, D=b.get_dofs())))
    assert_allclose(sols[0], sols[1], atol=1e-12)


def test_laplace_beltrami():
    """-Δu + u = 3x on unit sphere has the solution u = x."""
    errs = []
    for nrefs in [2, 3]:
        m = MeshTri2.init_sphere(nrefs)
        b = Basis(m, ElementTriP2())
        A = BilinearForm(
            lambda u, v, w: dot(grad(u), grad(v)) + u * v
        ).assemble(b)
        f = LinearForm(lambda v, w: 3. * w.x[0] * v).assemble(b)
        u = solve(A, f)
        errs.append(np.sqrt(float(Functional(
            lambda w: (w.u - w.x[0]) ** 2
        ).assemble(b, u=b.interpolate(u)))))
        assert_allclose(float(area.assemble(b)), 4. * np.pi, rtol=1e-4)
    assert errs[1] < 1e-5
    assert np.log2(errs[0] / errs[1]) > 2.9


def test_sphere_normals():
    b = Basis(MeshTri.init_sphere(2), ElementTriP1())
    # normals are unit and parallel to the position vector up to orientation
    n2 = Functional(lambda w: (dot(w.n, w.n) - 1.0) ** 2).assemble(b)
    assert float(n2) < 1e-24
    par = Functional(lambda w: dot(w.n, w.x) ** 2 / dot(w.x, w.x)).assemble(b)
    assert float(par) / (4 * np.pi) > .98 ** 2


def test_planar_truss():
    """Two-bar truss with an analytical solution."""
    m = MeshLine1(np.array([[0., 1., 2.],
                            [0., 1., 0.]]),
                  np.array([[0, 1], [1, 2]]))
    b = Basis(m, ElementVector(ElementLineP1(), 2))

    @BilinearForm
    def truss(u, v, w):
        return dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t)

    K = truss.assemble(b)
    f = np.zeros(b.N)
    # nodal DOFs of vertex v of a vector P1 basis: 2 v, 2 v + 1
    f[2 * 1 + 1] = -1.
    u = solve(*condense(K, f, D=np.array([0, 1, 4, 5])))
    assert_allclose(u[[2, 3]], [0., -np.sqrt(2.)], atol=1e-12)


def test_space_curve():
    s = np.linspace(0, 1, 5)
    m = MeshLine1(np.array([s, 2 * s, 2 * s]),
                  np.array([np.arange(4), np.arange(1, 5)]))
    b = Basis(m, ElementLineP1())
    assert_allclose(float(area.assemble(b)), 3.)
    # the unit tangent (1, 2, 2) / 3: its integral over the length 3
    for i, ti in enumerate([1. / 3, 2. / 3, 2. / 3]):
        assert_allclose(float(Functional(lambda w: w.t[i]).assemble(b)), 3 * ti)
    fb = FacetBasis(m, ElementLineP1())
    assert_allclose(float(area.assemble(fb)), 2.)
    assert_allclose(np.sort(np.asarray(fb.normals)[0, :, 0]),
                    [-1. / 3, 1. / 3])


def _member_forces(m, u, b):
    """Axial force t^T (grad u) t per element (EA = 1), via P0 test functions."""
    b0 = Basis(m, ElementLineP0())
    N = LinearForm(lambda v, w: dot(dot(grad(w.u), w.t), w.t) * v).assemble(b0, u=b.interpolate(u))
    L = LinearForm(lambda v, w: 1.0 * v).assemble(b0)
    return np.asarray(N) / np.asarray(L)


def test_truss_2d_member_forces():
    """Two bars at 45 degrees, load P = 1 down at the apex: N = -P / (2 sin 45)."""
    m = MeshLine1(np.array([[0., 1., 2.], [0., 1., 0.]]), np.array([[0, 1], [1, 2]]))
    b = Basis(m, ElementVector(ElementLineP1(), 2))
    K = BilinearForm(lambda u, v, w: dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t)).assemble(b)
    f = np.zeros(b.N)
    f[3] = -1.0
    u = solve(*condense(K, f, D=np.array([0, 1, 4, 5])))
    assert_allclose(_member_forces(m, u, b), [-1 / np.sqrt(2)] * 2, atol=1e-12)


def test_truss_3d_member_forces():
    """A tripod: three bars from the apex (0, 0, 1) to supports on the unit
    circle, load P = 1 down: N = -P / (3 cos 45) in each bar; a fourth,
    horizontal load case adds the bending-free distribution of a horizontal
    force H = 1 in the x direction (statically determinate)."""
    ang = 2 * np.pi * np.arange(3) / 3
    p = np.hstack((np.array([[0.], [0.], [1.]]), np.vstack((np.cos(ang), np.sin(ang), np.zeros(3)))))
    t = np.array([[0, 0, 0], [1, 2, 3]])
    m = MeshLine1(p, t)
    assert m.gdim() == 3
    b = Basis(m, ElementVector(ElementLineP1(), 3))
    assert b.N == 12
    K = BilinearForm(lambda u, v, w: dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t)).assemble(b)
    D = np.arange(3, 12)
    for load, expected in (((0., 0., -1.), None), ((1., 0., 0.), None)):
        f = np.zeros(b.N)
        f[:3] = load
        u = solve(*condense(K, f, D=D))
        N = _member_forces(m, u, b)
        # equilibrium at the apex: sum of N * (unit vector from apex to support) = -load
        e = (p[:, 1:] - p[:, [0]]) / np.linalg.norm(p[:, 1:] - p[:, [0]], axis=0)
        assert_allclose(e @ N, -np.array(load), atol=1e-12)
        if load[2] != 0:
            assert_allclose(N, [-np.sqrt(2) / 3] * 3, atol=1e-12)


def _sphere_eigenvalues(m, k=9):
    sla = pytest.importorskip("scipy.sparse.linalg")
    b = Basis(m, ElementTriP1())
    A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(b).to_scipy()
    M = BilinearForm(lambda u, v, w: u * v).assemble(b).to_scipy()
    return np.sort(sla.eigsh(A, k, M, sigma=-0.5)[0])


def test_laplace_beltrami_eigenvalues():
    """-Δ_Γ u = l (l + 1) u on the unit sphere (P1 on MeshTri1 in 3D): the
    eigenvalues 0, 2 (x3), 6 (x5) converge at rate 2."""
    exact = np.array([0.] + [2.] * 3 + [6.] * 5)
    errs = [np.abs(_sphere_eigenvalues(MeshTri.init_sphere(n)) - exact).max() for n in (2, 3, 4)]
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert np.all(rates > 1.8), (errs, rates)


def test_laplace_beltrami_spherical_harmonic():
    """-Δ_Γ u + u = 7 x y: u = x y (a degree-2 spherical harmonic, l (l + 1) = 6)."""
    errs = []
    for n in (2, 3, 4):
        m = MeshTri.init_sphere(n)
        b = Basis(m, ElementTriP1())
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + u * v).assemble(b)
        f = LinearForm(lambda v, w: 7. * w.x[0] * w.x[1] * v).assemble(b)
        u = solve(A, f)
        e = Functional(lambda w: (w.u - w.x[0] * w.x[1]) ** 2).assemble(b, u=b.interpolate(u))
        errs.append(np.sqrt(float(e)))
    rates = np.log2(np.array(errs[:-1]) / errs[1:])
    assert np.all(rates > 1.8), (errs, rates)


def _hemisphere(n):
    """The upper half (z > 0) of MeshTri.init_sphere(n): its boundary is the
    polygon of the vertices on the equator z = 0."""
    s = MeshTri.init_sphere(n)
    t = s.t[:, s.elements_satisfying(lambda x: x[2] > 0)]
    ix, inv = np.unique(t, return_inverse=True)
    return MeshTri(s.p[:, ix], inv.reshape(t.shape))


def test_surface_facet_basis_conormal():
    """FacetBasis on an open surface: the boundary edges with outward
    conormals, tangent to the cells and orthogonal to the edges."""
    m = _hemisphere(3)
    fb = FacetBasis(m, ElementTriP1())
    f = m.facets[:, m.boundary_facets()]
    assert np.allclose(m.p[2, f], 0.0)
    perimeter = np.linalg.norm(m.p[:, f[1]] - m.p[:, f[0]], axis=0).sum()
    assert_allclose(float(area.assemble(fb)), perimeter, rtol=1e-12)
    nu = np.asarray(fb.normals)  # (3, nfacets, nqp)
    assert_allclose(np.linalg.norm(nu, axis=0), 1.0)
    edge = m.p[:, f[1]] - m.p[:, f[0]]
    assert np.abs(np.einsum("in,inq->nq", edge, nu)).max() < 1e-12
    # at the equator the sphere is vertical: the conormals point down
    assert nu[2].max() < -0.9
    # w.n on a surface FacetBasis is the conormal: int nu . (0, 0, -1)
    down = Functional(lambda w: -w.n[2]).assemble(fb)
    assert float(down) > 0.9 * perimeter


def test_curve_in_2d_cell_normals():
    """A circle as a closed curve in 2D: w.n is the unit normal of the cells
    (outward for counterclockwise vertices), w.t the unit tangent."""
    n = 64
    ang = 2 * np.pi * np.arange(n) / n
    m = MeshLine1(np.vstack((np.cos(ang), np.sin(ang))), np.vstack((np.arange(n), (np.arange(n) + 1) % n)))
    b = Basis(m, ElementLineP1())
    L = float(area.assemble(b))
    assert abs(L - 2 * np.pi) < 1e-2
    # (J_2, -J_1) for counterclockwise traversal points outward
    out = Functional(lambda w: dot(w.n, w.x)).assemble(b)
    assert float(out) > 0.99 * L
    tn = Functional(lambda w: dot(w.n, w.t) ** 2).assemble(b)
    assert float(tn) < 1e-24
    # a closed curve has no boundary
    assert len(m.boundary_facets()) == 0


@pytest.mark.parametrize("case", ["curve", "surface"])
def test_matrices_match_skfem(case):
    """The same embedded meshes in scikit-fem (MappingManifold)."""
    skfem = pytest.importorskip("skfem")
    import skfem.helpers as SH
    if case == "curve":
        s = np.linspace(0, 1, 6)
        p = np.array([np.cos(3 * s), np.sin(3 * s), s])
        t = np.array([np.arange(5), np.arange(1, 6)])
        E, Es = ElementVector(ElementLineP1(), 3), skfem.ElementVector(skfem.ElementLineP1(), 3)
        M, Ms = MeshLine1, skfem.MeshLine1
    else:
        m = _hemisphere(2)
        p, t = m.p, m.t
        E, Es = ElementTriP2(), skfem.ElementTriP2()
        M, Ms = MeshTri, skfem.MeshTri1
    ours = Basis(M(p, t), E)
    theirs = skfem.Basis(Ms(p, t, sort_t=False), Es)
    if case == "curve":
        A = BilinearForm(lambda u, v, w: dot(dot(grad(u), w.t), w.t) * dot(dot(grad(v), w.t), w.t)
                         + dot(u, v)).assemble(ours).toarray()
        B = skfem.BilinearForm(lambda u, v, w: SH.dot(SH.dot(SH.grad(u), w.t), w.t)
                               * SH.dot(SH.dot(SH.grad(v), w.t), w.t) + SH.dot(u, v)).assemble(theirs).toarray()
        assert_allclose(A, B, atol=1e-12)
    else:
        spatial = pytest.importorskip("scipy.spatial")
        A = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) + w.n[2] * u * v).assemble(ours).toarray()
        B = skfem.BilinearForm(lambda u, v, w: SH.dot(SH.grad(u), SH.grad(v)) + w.n[2] * u * v).assemble(theirs).toarray()
        ix = spatial.cKDTree(np.asarray(theirs.doflocs).T).query(np.asarray(ours.doflocs).T)[1]
        assert_allclose(A, B[np.ix_(ix, ix)], atol=1e-12)
        fa = float(area.assemble(FacetBasis(M(p, t), E)))
        fb = skfem.Functional(lambda w: 1.0 + 0.0 * w.x[0]).assemble(skfem.FacetBasis(Ms(p, t, sort_t=False), Es))
        assert_allclose(fa, fb)
