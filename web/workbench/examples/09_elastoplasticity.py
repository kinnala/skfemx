# label: Elastoplasticity · J2 return map, quadrature-point history
# Small-strain J2 plasticity with linear isotropic hardening: a unit cube
# stretched in x, Newton's method in load steps. The plastic strain and the
# equivalent plastic strain are quadrature-point arrays (QuadratureField
# workflow); the stress is an expression Field compiled into the residual,
# the consistent tangent is materialized as (3, 3, 3, 3, nelems, nqp) data.
# The force-displacement curve is checked against the uniaxial solution.
# (examples/elastoplasticity.py also has the NumPy version of the return map.)
import numpy as np
from skfemx import *
from skfemx.expr import stack

E, nu, sigma_y, H = 200e3, 0.3, 250.0, 10e3
mu, kappa = E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu))
I3 = np.eye(3)

def trial(w):
    e = sym_grad(w.u) - w.eps_p
    s = 2 * mu * (e - trace(e) / 3 * I3)
    q = np.sqrt(ddot(s, s) + 1e-30)
    dg = np.maximum(q - np.sqrt(2 / 3) * (sigma_y + H * w.alpha), 0.0) / (2 * mu + 2 / 3 * H)
    return s, q, dg

def sigma(w):
    s, q, dg = trial(w)
    return kappa * trace(sym_grad(w.u)) * I3 + s - 2 * mu * dg * s / q

def tangent(w):
    s, q, dg = trial(w)
    n, theta = s / q, 1 - 2 * mu * dg / q
    tbar = np.sign(dg) * (1 / (1 + H / (3 * mu)) - 1 + theta)
    return stack([kappa * I3[i, j] * I3[k, l]
                  + 2 * mu * theta * (0.5 * (I3[i, k] * I3[j, l] + I3[i, l] * I3[j, k]) - I3[i, j] * I3[k, l] / 3)
                  - 2 * mu * tbar * n[i, j] * n[k, l]
                  for i in range(3) for j in range(3) for k in range(3) for l in range(3)])

@BilinearForm
def jacobian(u, v, w):
    eu = sym_grad(u)
    return ddot(stack([stack([(w.C[i, j] * eu).sum() for j in range(3)]) for i in range(3)]), sym_grad(v))

@LinearForm
def internal_force(v, w):
    return ddot(w.s, sym_grad(v))

t = np.linspace(0, 1, 5)
m = MeshTet.init_tensor(t, t, t)
basis = Basis(m, ElementVector(ElementTetP1()))
on = lambda c, v: (lambda x: np.isclose(x[c], v))
Dx1 = np.asarray(basis.get_dofs(on(0, 1.0)).all("u^1"))
D = np.unique(np.concatenate([np.asarray(basis.get_dofs(on(0, 0.0)).all("u^1")),
                              np.asarray(basis.get_dofs(on(1, 0.0)).all("u^2")),
                              np.asarray(basis.get_dofs(on(2, 0.0)).all("u^3")), Dx1]))

x = np.zeros(basis.N)
eps_p = np.zeros((3, 3, basis.nelems, basis.nqp))
alpha = basis.zero_w()
steps, umax = 12, 4e-3
for step in range(1, steps + 1):
    x[Dx1] = umax * step / steps
    for it in range(25):
        h = dict(u=x, eps_p=eps_p, alpha=alpha)
        r = np.asarray(internal_force.assemble(basis, s=basis.interpolate(sigma, **h)))
        if np.linalg.norm(np.delete(r, D)) < 1e-8 * max(1.0, abs(r[Dx1].sum())):
            break
        C = np.asarray(basis.interpolate(tangent, **h)).reshape(3, 3, 3, 3, basis.nelems, basis.nqp)
        x += solve(*condense(jacobian.assemble(basis, C=C), -r, D=D), solver="cholesky")
    h = dict(u=x, eps_p=eps_p, alpha=alpha)
    eps_p = basis.interpolate(lambda w: w.eps_p + trial(w)[2] * trial(w)[0] / trial(w)[1], **h).value
    alpha = basis.interpolate(lambda w: w.alpha + np.sqrt(2 / 3) * trial(w)[2], **h).value
    eps = umax * step / steps
    ref = E * eps if eps <= sigma_y / E else sigma_y + E * H / (E + H) * (eps - sigma_y / E)
    print(f"step {step:2d}: {it} Newton iterations, force {r[Dx1].sum():9.4f}, uniaxial {ref:9.4f}")

# equivalent plastic strain, projected onto P1 for plotting
alpha_p1 = Basis(m, ElementTetP1()).project(alpha)
print(f"equivalent plastic strain {alpha_p1.min():.3e} .. {alpha_p1.max():.3e}")
