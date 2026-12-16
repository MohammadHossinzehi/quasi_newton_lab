"""Solvers for the trust region subproblem

    minimise  m(p) = g'p + 0.5 p'Bp   subject to  ||p|| <= delta.

Three solvers with three different trade-offs:

* :func:`cauchy_point`  - steepest descent step minimising m along -g. Cheap,
  and every other solver is required to do at least this well.
* :func:`dogleg`        - piecewise linear path from the Cauchy point to the
  Newton step. Needs B positive definite; falls back to Cauchy otherwise.
* :func:`steihaug_cg`   - truncated conjugate gradient (Steihaug-Toint). Only
  needs Hessian-vector products, stops on the boundary or on negative
  curvature. This is what scales to large problems.
* :func:`exact`         - global minimiser via the eigendecomposition and the
  secular equation, including the so-called hard case. O(n^3), but it is the
  ground truth the cheaper solvers are tested against.
"""
from __future__ import annotations

import numpy as np


def model(g, B, p):
    return float(g @ p + 0.5 * p @ (B @ p))


def _to_boundary(p, d, delta):
    """tau >= 0 with ||p + tau d|| = delta."""
    a = d @ d
    b = 2 * p @ d
    c = p @ p - delta * delta
    disc = max(b * b - 4 * a * c, 0.0)
    return (-b + np.sqrt(disc)) / (2 * a)


def cauchy_point(g, B, delta):
    gn = np.linalg.norm(g)
    if gn == 0:
        return np.zeros_like(g)
    gBg = g @ B @ g
    tau = 1.0 if gBg <= 0 else min(gn ** 3 / (delta * gBg), 1.0)
    return -tau * delta / gn * g


def dogleg(g, B, delta):
    try:
        L = np.linalg.cholesky(B)
    except np.linalg.LinAlgError:
        return cauchy_point(g, B, delta)
    pB = -np.linalg.solve(L.T, np.linalg.solve(L, g))
    if np.linalg.norm(pB) <= delta:
        return pB
    pU = -(g @ g) / (g @ B @ g) * g
    nU = np.linalg.norm(pU)
    if nU >= delta:
        return -delta / np.linalg.norm(g) * g
    tau = _to_boundary(pU, pB - pU, delta)
    return pU + tau * (pB - pU)


def steihaug_cg(g, hessp, delta, tol=None, maxiter=None):
    """Steihaug-Toint truncated CG. ``hessp(v)`` returns B @ v.

    Returns ``(p, info)`` where info is 'converged', 'boundary',
    'negative_curvature' or 'maxiter'.
    """
    n = g.size
    maxiter = maxiter or 2 * n
    gn = np.linalg.norm(g)
    if tol is None:
        tol = min(0.5, np.sqrt(gn)) * gn  # superlinear forcing sequence
    z = np.zeros(n)
    r = g.copy()
    d = -r
    if gn <= tol:
        return z, "converged"
    for _ in range(maxiter):
        Bd = hessp(d)
        dBd = d @ Bd
        if dBd <= 0:
            # negative curvature: go to the boundary along d, picking the
            # root that gives the lower model value
            a, b_, c = d @ d, 2 * z @ d, z @ z - delta * delta
            disc = np.sqrt(max(b_ * b_ - 4 * a * c, 0.0))
            cands = [z + t * d for t in ((-b_ + disc) / (2 * a), (-b_ - disc) / (2 * a))]
            vals = [g @ p + 0.5 * p @ hessp(p) for p in cands]
            return cands[int(np.argmin(vals))], "negative_curvature"
        alpha = (r @ r) / dBd
        z_new = z + alpha * d
        if np.linalg.norm(z_new) >= delta:
            return z + _to_boundary(z, d, delta) * d, "boundary"
        r_new = r + alpha * Bd
        if np.linalg.norm(r_new) <= tol:
            return z_new, "converged"
        beta = (r_new @ r_new) / (r @ r)
        d = -r_new + beta * d
        z, r = z_new, r_new
    return z, "maxiter"


def exact(g, B, delta, tol=1e-12, maxiter=200):
    """Global minimiser of the trust region subproblem (More-Sorensen style).

    Uses B = Q diag(lam) Q'. For a shift mu >= max(0, -lam_min) the step is
    p(mu) = -sum_i (q_i'g)/(lam_i + mu) q_i, and we solve the secular
    equation 1/||p(mu)|| = 1/delta with safeguarded Newton (it is nearly
    linear in mu, which is why this form converges so fast).
    """
    lam, Q = np.linalg.eigh(0.5 * (B + B.T))
    gt = Q.T @ g
    lmin = lam[0]
    scale = max(1.0, np.max(np.abs(lam)))
    eps = 1e-12 * scale

    def p_of(mu):
        return -gt / (lam + mu)

    # interior Newton step if B is positive definite and the step fits
    if lmin > eps:
        pt = p_of(0.0)
        if np.linalg.norm(pt) <= delta:
            return Q @ pt

    lo = max(0.0, -lmin)
    # hard case: g orthogonal to the lowest eigenspace and the shifted step
    # is still inside the region -> add an eigenvector component
    low = np.abs(lam - lmin) <= eps
    if np.linalg.norm(gt[low]) <= 1e-10 * max(1.0, np.linalg.norm(g)):
        mu = lo
        denom = lam + mu
        pt = np.zeros_like(gt)
        nz = ~low
        pt[nz] = -gt[nz] / denom[nz]
        pn = np.linalg.norm(pt)
        if pn <= delta:
            tau = np.sqrt(max(delta * delta - pn * pn, 0.0))
            e = np.zeros_like(gt)
            e[np.argmax(low)] = 1.0
            return Q @ (pt + tau * e)

    # bracket the root of phi(mu) = 1/delta - 1/||p(mu)|| on (lo, hi]
    hi = lo + np.linalg.norm(g) / delta + scale
    mu = lo + 1e-3 * (hi - lo) if lo > 0 else 0.0
    for _ in range(maxiter):
        if mu <= lo:
            mu = lo + 1e-10 * max(1.0, hi - lo)
        pt = p_of(mu)
        pn = np.linalg.norm(pt)
        phi = 1.0 / delta - 1.0 / pn
        if abs(pn - delta) <= tol * delta:
            break
        if pn > delta:   # step too long -> mu too small
            lo = mu
        else:
            hi = mu
        # derivative of 1/||p||: d/dmu ||p|| = -sum gt^2/(lam+mu)^3 / ||p||
        dpn = -np.sum(gt ** 2 / (lam + mu) ** 3) / pn
        dphi = dpn / pn ** 2
        mu_new = mu - phi / dphi if dphi != 0 else 0.5 * (lo + hi)
        if not (lo < mu_new < hi):
            mu_new = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(1.0, hi):
            mu = mu_new
            break
        mu = mu_new
    pt = p_of(mu)
    pn = np.linalg.norm(pt)
    if pn > delta:
        pt *= delta / pn
    return Q @ pt
