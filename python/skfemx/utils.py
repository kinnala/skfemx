"""``skfem.utils`` names: solvers, condensation and adaptive marking."""

import numpy as np

from .eigen import solve_eigen, solver_eigen_scipy, solver_eigen_scipy_sym
from .iterative import build_pc_diag, build_pc_ilu, solver_iter_krylov, solver_iter_pcg
from .lazy import bmat, condense, enforce, solve


def adaptive_theta(est, theta=0.5, max=None):
    """The elements to refine: those whose estimator exceeds ``theta`` times
    its maximum (or times ``max``), as scikit-fem's ``adaptive_theta``."""
    est = np.asarray(est)
    if max is None:
        return np.nonzero(theta * np.max(est) < est)[0].astype(np.int32)
    return np.nonzero(theta * max < est)[0].astype(np.int32)


__all__ = ["solve", "condense", "enforce", "bmat", "solver_iter_pcg", "solver_iter_krylov", "build_pc_diag",
           "build_pc_ilu", "adaptive_theta", "solve_eigen", "solver_eigen_scipy", "solver_eigen_scipy_sym"]
