"""skfemx.models: the predefined forms, with handwritten kernels on
straight-sided simplices (src/model_kernels.rs)."""

import numpy as np
import pytest

import skfemx as F
from skfemx.models import lame_parameters, laplace, linear_elasticity, mass, unit_load, vector_laplace

X = np.linspace(0, 1, 4) ** 1.3


def generic(form):
    """The same form without its kernel tag."""
    return F.BilinearForm(form.form)


def _mat(A):
    return A.toarray()


SIMPLICES = [
    (F.MeshLine1(X), [F.ElementLineP1, F.ElementLineP2]),
    (F.MeshTri.init_tensor(X, X + 0.1 * X ** 2), [F.ElementTriP1, F.ElementTriP2]),
    (F.MeshTet.init_tensor(X, X, 0.5 * X), [F.ElementTetP1, F.ElementTetP2]),
]


@pytest.mark.parametrize("m, elems", SIMPLICES)
def test_kernels_match_generic_forms(m, elems):
    for E in elems:
        b = F.Basis(m, E())
        vb = F.Basis(m, F.ElementVector(E()))
        lam, mu = lame_parameters(3.0, 0.3)
        for form, basis in ((laplace, b), (mass, b), (vector_laplace, vb), (linear_elasticity(lam, mu), vb)):
            assert getattr(form, "_kernel", None) is not None
            A, G = _mat(form.assemble(basis)), _mat(generic(form).assemble(basis))
            assert np.abs(A - G).max() <= 1e-14 * np.abs(G).max(), (E, form)
            # the cached pattern holds the same values
            assert np.array_equal(_mat(form.assemble(basis, cache=True)), A)


@pytest.mark.parametrize("make", [
    lambda: (F.Basis(F.MeshQuad().refined(2), F.ElementQuad2()), laplace),
    lambda: (F.Basis(F.MeshTri2.init_circle(1), F.ElementTriP2()), mass),
    lambda: (F.Basis(F.MeshTri.init_sphere(1), F.ElementTriP1()), laplace),
    lambda: (F.FacetBasis(F.MeshTri().refined(2), F.ElementTriP1()), mass),
    lambda: (F.Basis(F.MeshTri().refined(2), F.ElementTriP1(), intorder=1), mass),
    lambda: (F.Basis(F.MeshQuad().refined(2), F.ElementVector(F.ElementQuad1())), linear_elasticity(1.0, 2.0)),
])
def test_fallback_is_the_generic_path(make):
    """Where no kernel applies (or the quadrature is not exact), the result is
    the generic one, bit for bit."""
    b, form = make()
    A, G = _mat(form.assemble(b)), _mat(generic(form).assemble(b))
    if b.intorder == 1 and not b._is_facet:
        # under-integrated: the kernel uses the basis' own quadrature
        assert np.allclose(A, G, rtol=1e-14, atol=1e-16)
    else:
        assert np.array_equal(A, G)


def test_models_solve():
    m = F.MeshTet().refined(2)
    b = F.Basis(m, F.ElementTetP2())
    u = F.solve(*F.condense(laplace.assemble(b), unit_load.assemble(b), D=b.get_dofs()))
    assert 0.0 < u.max() < 0.1
