"""Small-strain J2 plasticity with linear isotropic hardening.

A unit cube is stretched in x under displacement control (symmetry
conditions on x = 0, y = 0, z = 0), in load steps with Newton's method. The
history variables (plastic strain and equivalent plastic strain) live at
the quadrature points as arrays of shape (3, 3, nelems, nqp) and (nelems,
nqp). The radial return map is written once in the form language:

* ``basis.interpolate(sigma, u=x, eps_p=..., alpha=...)`` is an expression
  Field; passed to the residual LinearForm it is compiled into that form
  (never stored at quadrature points);
* the consistent tangent is materialized as quadrature data of shape
  (3, 3, 3, 3, nelems, nqp) and passed to the BilinearForm of the Jacobian;
* after each converged step the history update is materialized.

The stress state is homogeneous, so the force-displacement curve must match
the analytic uniaxial response sigma = E eps (elastic) and
sigma = sigma_y + E K / (E + K) (eps - sigma_y / E) (plastic).

The same loop runs with the return map evaluated in NumPy on the
materialized strain (``numpy=True``), for users who prefer NumPy.
"""

import numpy as np

from skfemx import (
    Basis, BilinearForm, ElementTetP1, ElementVector, LinearForm, MeshTet, condense, solve,
)
from skfemx.helpers import ddddot, ddot, prod, sym_grad, trace

E, nu = 200e3, 0.3                 # MPa
sigma_y, H = 250.0, 10e3           # yield stress, isotropic hardening modulus
mu = E / (2 * (1 + nu))
kappa = E / (3 * (1 - 2 * nu))     # bulk modulus

I3 = np.eye(3)
II = np.einsum("ij,kl->ijkl", I3, I3)
Isym = 0.5 * (np.einsum("ik,jl->ijkl", I3, I3) + np.einsum("il,jk->ijkl", I3, I3))


# ------------------------------------------------- return map, form language

def _trial(w):
    eps = sym_grad(w.u)
    e = eps - w.eps_p
    s = 2 * mu * (e - trace(e) / 3 * I3)            # trial deviatoric stress
    q = np.sqrt(ddot(s, s) + 1e-30)                 # |s_trial|
    f = q - np.sqrt(2 / 3) * (sigma_y + H * w.alpha)
    dgamma = np.maximum(f, 0.0) / (2 * mu + 2 / 3 * H)
    return eps, e, s, q, dgamma


def sigma(w):
    eps, e, s, q, dg = _trial(w)
    return kappa * trace(eps) * I3 + s - 2 * mu * dg * s / q


def eps_p_new(w):
    eps, e, s, q, dg = _trial(w)
    return w.eps_p + dg * s / q


def alpha_new(w):
    eps, e, s, q, dg = _trial(w)
    return w.alpha + np.sqrt(2 / 3) * dg


def tangent(w):
    """Consistent tangent C_ijkl (Simo and Hughes, box 3.2)."""
    eps, e, s, q, dg = _trial(w)
    n = s / q
    theta = 1 - 2 * mu * dg / q
    theta_bar = np.sign(dg) * (1 / (1 + H / (3 * mu)) - 1 + theta)
    return (kappa * II + 2 * mu * theta * (Isym - II / 3)
            - 2 * mu * theta_bar * prod(n, n))


# ------------------------------------------------------- return map, NumPy

def return_map_numpy(G, eps_p, alpha):
    """The same update on arrays: G = grad u, (3, 3, nelems, nqp)."""
    eps = 0.5 * (G + G.transpose(1, 0, 2, 3))
    e = eps - eps_p
    tr = np.einsum("ii...", e)
    s = 2 * mu * (e - tr / 3 * I3[:, :, None, None])
    q = np.sqrt(np.einsum("ij...,ij...", s, s) + 1e-30)
    dg = np.maximum(q - np.sqrt(2 / 3) * (sigma_y + H * alpha), 0) / (2 * mu + 2 / 3 * H)
    n = s / q
    sig = kappa * np.einsum("ii...", eps) * I3[:, :, None, None] + s - 2 * mu * dg * n
    theta = 1 - 2 * mu * dg / q
    theta_bar = np.sign(dg) * (1 / (1 + H / (3 * mu)) - 1 + theta)
    C = (kappa * II[..., None, None] + 2 * mu * theta * (Isym - II / 3)[..., None, None]
         - 2 * mu * theta_bar * np.einsum("ij...,kl...->ijkl...", n, n))
    return sig, eps_p + dg * n, alpha + np.sqrt(2 / 3) * dg, C


# ------------------------------------------------------------------- forms

@BilinearForm
def jacobian(u, v, w):
    return ddddot(w.C, prod(sym_grad(u), sym_grad(v)))


@LinearForm
def internal_force(v, w):
    return ddot(w.s, sym_grad(v))


def run(numpy=False, steps=12, umax=4e-3, n=4, verbose=True):
    t = np.linspace(0, 1, n + 1)
    mesh = MeshTet.init_tensor(t, t, t)
    basis = Basis(mesh, ElementVector(ElementTetP1()))
    on = lambda c, v: (lambda x: np.isclose(x[c], v))
    Dx0 = basis.get_dofs(on(0, 0.0)).all("u^1")
    Dy0 = basis.get_dofs(on(1, 0.0)).all("u^2")
    Dz0 = basis.get_dofs(on(2, 0.0)).all("u^3")
    Dx1 = np.asarray(basis.get_dofs(on(0, 1.0)).all("u^1"))
    D = np.unique(np.concatenate([np.asarray(d) for d in (Dx0, Dy0, Dz0, Dx1)]))

    x = np.zeros(basis.N)
    eps_p = np.zeros((3, 3, basis.nelems, basis.nqp))
    alpha = np.zeros((basis.nelems, basis.nqp))
    curve = [(0.0, 0.0)]
    for step in range(1, steps + 1):
        x[Dx1] = umax * step / steps
        for it in range(25):
            if numpy:
                sig, _, _, C = return_map_numpy(basis.interpolate(x).grad, eps_p, alpha)
                s = sig
            else:
                h = dict(u=x, eps_p=eps_p, alpha=alpha)
                s = basis.interpolate(sigma, **h)                         # inlined below
                C = np.asarray(basis.interpolate(tangent, **h))
            r = np.asarray(internal_force.assemble(basis, s=s))
            res = np.linalg.norm(np.delete(r, D))
            if res < 1e-8 * max(1.0, np.abs(r[Dx1]).sum()):
                break
            x += solve(*condense(jacobian.assemble(basis, C=C), -r, D=D), solver="cholesky")
        if verbose:
            print(f"step {step:2d}: {it} Newton iterations, residual {res:.2e}")
        # history update (materialized)
        if numpy:
            _, eps_p, alpha, _ = return_map_numpy(basis.interpolate(x).grad, eps_p, alpha)
        else:
            h = dict(u=x, eps_p=eps_p, alpha=alpha)
            eps_p, alpha = (np.asarray(basis.interpolate(eps_p_new, **h)),
                            np.asarray(basis.interpolate(alpha_new, **h)))
        curve.append((umax * step / steps, r[Dx1].sum()))   # reaction on x = 1 (unit area)
    return np.array(curve)


def analytic(eps):
    """Uniaxial stress for a monotone strain path."""
    ey = sigma_y / E
    return np.where(eps <= ey, E * eps, sigma_y + E * H / (E + H) * (eps - ey))


if __name__ == "__main__":
    for use_numpy in (False, True):
        print("return map in", "NumPy" if use_numpy else "the form language (compiled)")
        c = run(numpy=use_numpy)
        ref = analytic(c[:, 0])
        for (u, f), fr in zip(c, ref):
            print(f"  u = {u:.5f}  force = {f:9.4f}  analytic = {fr:9.4f}")
        err = np.abs(c[:, 1] - ref).max() / ref.max()
        print(f"  max relative error {err:.2e}")
        assert err < 1e-8
