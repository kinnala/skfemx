"""enforce: the alternative to condense that keeps the system's size."""

import numpy as np
import pytest
from skfemx import (
    Basis,
    BilinearForm,
    ElementTriP1,
    LinearForm,
    MeshTri,
    _core,
    condense,
    enforce,
    solve,
)
from skfemx.helpers import dot, grad


@BilinearForm
def laplace(u, v, w):
    return dot(grad(u), grad(v))


@BilinearForm
def mass(u, v, w):
    return u * v


@LinearForm
def unit(v, w):
    return 1.0 * v


@pytest.fixture(scope="module")
def basis():
    return Basis(MeshTri().refined(3), ElementTriP1())


def _reference(A, b, x, D, diag):
    Ad = np.array(A.toarray(), copy=True)
    bd = np.array(b, dtype=float, copy=True)
    Ad[D, :] = 0.0
    Ad[D, D] = diag
    bd[D] = diag * x[D]
    return Ad, bd


def test_matrix_and_vector_match_scikit_fem(basis):
    A, b = laplace.assemble(basis).evaluate(), np.asarray(unit.assemble(basis))
    D = basis.get_dofs()
    Dv = np.asarray(D)
    x = basis.doflocs[0] + 2.0
    for diag in (1.0, 2.5):
        Ae, be = enforce(A, b, x=x, D=D, diag=diag)
        Ad, bd = _reference(A, b, x, Dv, diag)
        np.testing.assert_array_equal(Ae.evaluate().toarray(), Ad)
        np.testing.assert_array_equal(np.asarray(be), bd)
    # the pattern is kept (zeroed entries stay as explicit zeros)
    assert enforce(A, D=D).evaluate().nnz == A.nnz


def test_same_solution_as_condense(basis):
    A, b = laplace.assemble(basis), unit.assemble(basis)
    D = basis.get_dofs()
    x = basis.zeros()
    x[np.asarray(D)] = basis.doflocs[0, np.asarray(D)]
    u1 = solve(*condense(A, b, x=x, D=D))
    u2 = solve(*enforce(A, b, x=x, D=D))
    np.testing.assert_allclose(u2, u1, rtol=1e-12, atol=1e-12)
    # I instead of D
    I = np.setdiff1d(np.arange(basis.N), np.asarray(D))
    u3 = solve(*enforce(A, b, x=x, I=I))
    np.testing.assert_allclose(u3, u1, rtol=1e-12, atol=1e-12)


def test_return_forms(basis):
    A, b = laplace.assemble(basis), unit.assemble(basis)
    D = basis.get_dofs()
    Dv = np.asarray(D)
    # A only
    assert enforce(A, D=D).evaluate().shape == (basis.N, basis.N)
    # x without b: zero load, b[D] = x[D]
    x = np.arange(basis.N, dtype=float)
    _, be = enforce(A, x=x, D=D)
    expect = np.zeros(basis.N)
    expect[Dv] = x[Dv]
    np.testing.assert_array_equal(np.asarray(be), expect)
    # b without x: b[D] = 0, the inputs are not modified
    bv = np.asarray(b).copy()
    _, be = enforce(A, bv, D=D)
    assert not np.asarray(be)[Dv].any() and bv[Dv].any()
    # a mass matrix as b: rows D zeroed with diagonal 0
    M = mass.assemble(basis)
    _, Me = enforce(A, M, D=D)
    Md = M.evaluate().toarray().copy()
    Md[Dv, :] = 0.0
    np.testing.assert_array_equal(Me.evaluate().toarray(), Md)
    with pytest.raises(ValueError):
        enforce(A, b)
    with pytest.raises(ValueError):
        enforce(A, b, D=D, I=D)


def test_missing_diagonal_entry():
    # row 1 has no diagonal entry in the pattern: it is inserted
    A = _core.SparseMatrix.from_triplets(3, 3, [0, 0, 1, 2], [0, 1, 0, 2], [2.0, -1.0, -1.0, 2.0])
    Ae = enforce(A, D=[1], diag=3.0).evaluate()
    np.testing.assert_array_equal(Ae.toarray(), [[2.0, -1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
