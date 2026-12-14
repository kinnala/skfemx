"""Tensor helpers: prod (outer products of any rank), dddot and ddddot."""

import numpy as np
import pytest

from skfemx import (
    Basis, BilinearForm, ElementTetP1, ElementVector, Functional, MeshTet,
    ddddot, dddot, ddot, prod, sym_grad,
)
from skfemx.expr import stack


@pytest.fixture(scope="module")
def basis():
    t = np.linspace(0, 1, 4)
    return Basis(MeshTet.init_tensor(t, t, t), ElementVector(ElementTetP1()))


def test_prod_and_contractions_match_einsum(basis):
    rng = np.random.default_rng(1)
    shape = (basis.nelems, basis.nqp)
    a, b, c = (rng.standard_normal((3,) + shape) for _ in range(3))
    A, B = (rng.standard_normal((3, 3) + shape) for _ in range(2))
    T = rng.standard_normal((3, 3, 3) + shape)
    C = rng.standard_normal((3, 3, 3, 3) + shape)
    w = dict(a=a, b=b, c=c, A=A, B=B, T=T, C=C)

    cases = {
        # vector outer products, as in skfem.helpers.prod
        lambda w: ddot(prod(w.a, w.b), w.A): np.einsum("i...,j...,ij...", a, b, A),
        lambda w: dddot(prod(w.a, w.b, w.c), w.T): np.einsum("i...,j...,k...,ijk...", a, b, c, T),
        # matrix outer product: the rank-4 tensor A_ij B_kl
        lambda w: ddddot(w.C, prod(w.A, w.B)): np.einsum("ijkl...,ij...,kl...", C, A, B),
        lambda w: dddot(prod(w.A, w.a), w.T): np.einsum("ij...,k...,ijk...", A, a, T),
    }
    for f, ref in cases.items():
        out = np.asarray(basis.interpolate(f, **w))
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
    # the outer product's shape
    assert np.asarray(basis.interpolate(lambda w: prod(w.A, w.B), **w)).shape == (3, 3, 3, 3) + shape


def test_ddddot_form_equals_explicit_contraction(basis):
    C = np.random.default_rng(2).standard_normal((3, 3, 3, 3, basis.nelems, basis.nqp))

    @BilinearForm
    def explicit(u, v, w):
        eu = sym_grad(u)
        return ddot(stack([stack([(w.C[i, j] * eu).sum() for j in range(3)]) for i in range(3)]), sym_grad(v))

    @BilinearForm
    def helpers(u, v, w):
        # (C : eps(u)) : eps(v) = C_ijkl eps(v)_ij eps(u)_kl; C has no major symmetry here
        return ddddot(w.C, prod(sym_grad(v), sym_grad(u)))

    A1, A2 = explicit.assemble(basis, C=C).toarray(), helpers.assemble(basis, C=C).toarray()
    np.testing.assert_allclose(A2, A1, rtol=1e-12, atol=1e-12 * np.abs(A1).max())


def test_rank_errors(basis):
    with pytest.raises(ValueError, match="ddddot"):
        float(Functional(lambda w: ddddot(w.A, w.A)).assemble(basis, A=np.ones((3, 3, basis.nelems, basis.nqp))))
    with pytest.raises(ValueError, match="dddot"):
        float(Functional(lambda w: dddot(w.A, w.A)).assemble(basis, A=np.ones((3, 3, basis.nelems, basis.nqp))))
