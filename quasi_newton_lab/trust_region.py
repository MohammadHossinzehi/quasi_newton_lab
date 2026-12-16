"""Trust region methods.

One driver, three model Hessians and four subproblem solvers:

    hessian   = 'exact' | 'sr1' | 'bfgs'
    subproblem = 'cauchy' | 'dogleg' | 'steihaug' | 'exact'

The classic named methods are just combinations:

    Newton-CG (trust region)   hessian='exact', subproblem='steihaug'
    Dogleg Newton              hessian='exact', subproblem='dogleg'
    SR1 trust region           hessian='sr1',   subproblem='steihaug' or 'exact'

The radius update follows Nocedal & Wright Algorithm 4.1: compare the actual
reduction with the model's predicted reduction, shrink on a poor ratio,
expand only when the model was good *and* the step hit the boundary.
"""
from __future__ import annotations

import numpy as np

from . import trust_subproblem as tsp
from .line_search_methods import sr1_update
from .objective import Objective, finish


def _bfgs_hessian_update(B, s, y):
    sy = s @ y
    if sy <= 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
        return B, False
    Bs = B @ s
    return B - np.outer(Bs, Bs) / (s @ Bs) + np.outer(y, y) / sy, True


def trust_region(obj: Objective, x0, hessian="exact", subproblem="steihaug",
                 delta0=1.0, delta_max=1e4, eta=1e-3, gtol=1e-6, maxiter=5000,
                 store_path=False):
    if subproblem not in ("cauchy", "dogleg", "steihaug", "exact"):
        raise ValueError(f"unknown subproblem solver {subproblem!r}")
    if hessian not in ("exact", "sr1", "bfgs"):
        raise ValueError(f"unknown Hessian model {hessian!r}")
    obj.reset()
    x = np.array(x0, dtype=float)
    n = x.size
    f, g = obj.fg(x)
    B = obj.hess(x) if hessian == "exact" else np.eye(n)
    delta = float(delta0)
    hist, path = [f], [x.copy()] if store_path else []
    success, message = False, "maximum iterations reached"
    stats = {"accepted": 0, "rejected": 0, "boundary_steps": 0,
             "negative_curvature": 0, "skipped_updates": 0}
    nit = 0
    first_qn = hessian != "exact"
    for nit in range(1, maxiter + 1):
        if np.linalg.norm(g, np.inf) <= gtol:
            nit -= 1
            success, message = True, "gradient norm below gtol"
            break
        if subproblem == "steihaug":
            p, info = tsp.steihaug_cg(g, lambda v: B @ v, delta)
            if info == "negative_curvature":
                stats["negative_curvature"] += 1
        elif subproblem == "dogleg":
            p = tsp.dogleg(g, B, delta)
        elif subproblem == "exact":
            p = tsp.exact(g, B, delta)
        else:
            p = tsp.cauchy_point(g, B, delta)
        pred = -tsp.model(g, B, p)
        if pred <= 0:
            # model offers no decrease (can only happen through round-off)
            delta *= 0.25
            stats["rejected"] += 1
            if delta < 1e-14 * max(1.0, np.linalg.norm(x)):
                message = "trust region collapsed"
                break
            continue
        f_new, g_new = obj.fg(x + p)
        ared = f - f_new if np.isfinite(f_new) else -np.inf
        rho = ared / pred
        pn = np.linalg.norm(p)
        on_boundary = pn >= 0.99 * delta
        if rho < 0.25:
            delta = 0.25 * pn
        elif rho > 0.75 and on_boundary:
            delta = min(2.0 * delta, delta_max)
        if on_boundary:
            stats["boundary_steps"] += 1
        accept = rho > eta
        if hessian != "exact" and np.isfinite(f_new):
            # quasi-Newton models are updated whether or not the step is
            # accepted: a rejected step still carries curvature information
            s, y = p, g_new - g
            if first_qn and s @ y > 0:
                B = (y @ y) / (s @ y) * np.eye(n)
                first_qn = False
            if hessian == "sr1":
                B, ok = sr1_update(B, s, y)
            else:
                B, ok = _bfgs_hessian_update(B, s, y)
            if not ok:
                stats["skipped_updates"] += 1
        if accept:
            stats["accepted"] += 1
            x, f, g = x + p, f_new, g_new
            if hessian == "exact":
                B = obj.hess(x)
            hist.append(f)
            if store_path:
                path.append(x.copy())
        else:
            stats["rejected"] += 1
        if delta < 1e-15 * max(1.0, np.linalg.norm(x)):
            message = "trust region collapsed"
            break
    else:
        nit = maxiter
    if np.linalg.norm(g, np.inf) <= gtol:
        success, message = True, "gradient norm below gtol"
    return finish(obj, f"tr_{hessian}_{subproblem}", x, f, g, nit, success, message,
                  hist, path, B=B, delta=delta, **stats)


def newton_cg(obj, x0, **kw):
    """Trust region Newton-CG (Steihaug): the large scale workhorse."""
    return trust_region(obj, x0, hessian="exact", subproblem="steihaug", **kw)


def sr1_trust_region(obj, x0, subproblem="steihaug", **kw):
    return trust_region(obj, x0, hessian="sr1", subproblem=subproblem, **kw)
