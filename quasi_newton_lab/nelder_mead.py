"""Nelder-Mead simplex search with the adaptive coefficients of Gao and Han
(2012), which fix the classic method's collapse in higher dimensions.

Derivative free, so it is the baseline every gradient based method should
beat on smooth problems; the benchmark makes that gap visible.
"""
from __future__ import annotations

import numpy as np

from .objective import Objective, finish


def nelder_mead(obj: Objective, x0, xatol=1e-8, fatol=1e-12, maxiter=None,
                adaptive=True, initial_step=0.05, store_path=False):
    obj.reset()
    x0 = np.array(x0, dtype=float)
    n = x0.size
    maxiter = maxiter or 400 * n
    if adaptive:
        a, b, c, d = 1.0, 1.0 + 2.0 / n, 0.75 - 1.0 / (2 * n), 1.0 - 1.0 / n
    else:
        a, b, c, d = 1.0, 2.0, 0.5, 0.5
    sim = [x0]
    for i in range(n):
        v = x0.copy()
        v[i] = v[i] * (1 + initial_step) if v[i] != 0 else 0.00025
        sim.append(v)
    sim = np.array(sim)
    fs = np.array([obj.f(v) for v in sim])
    hist, path = [], []
    counts = {"reflect": 0, "expand": 0, "contract_out": 0, "contract_in": 0, "shrink": 0}
    message, success = "maximum iterations reached", False
    nit = 0
    for nit in range(1, maxiter + 1):
        order = np.argsort(fs, kind="stable")
        sim, fs = sim[order], fs[order]
        hist.append(fs[0])
        if store_path:
            path.append(sim[0].copy())
        if (np.max(np.abs(sim[1:] - sim[0])) <= xatol
                and np.max(np.abs(fs[1:] - fs[0])) <= fatol):
            success, message = True, "simplex converged"
            nit -= 1
            break
        cen = sim[:-1].mean(axis=0)
        xr = cen + a * (cen - sim[-1])
        fr = obj.f(xr)
        if fr < fs[0]:
            xe = cen + b * (xr - cen)
            fe = obj.f(xe)
            if fe < fr:
                sim[-1], fs[-1] = xe, fe
                counts["expand"] += 1
            else:
                sim[-1], fs[-1] = xr, fr
                counts["reflect"] += 1
            continue
        if fr < fs[-2]:
            sim[-1], fs[-1] = xr, fr
            counts["reflect"] += 1
            continue
        if fr < fs[-1]:
            xc = cen + c * (xr - cen)
            fc = obj.f(xc)
            if fc <= fr:
                sim[-1], fs[-1] = xc, fc
                counts["contract_out"] += 1
                continue
        else:
            xc = cen - c * (cen - sim[-1])
            fc = obj.f(xc)
            if fc < fs[-1]:
                sim[-1], fs[-1] = xc, fc
                counts["contract_in"] += 1
                continue
        sim[1:] = sim[0] + d * (sim[1:] - sim[0])
        fs[1:] = [obj.f(v) for v in sim[1:]]
        counts["shrink"] += 1
    else:
        nit = maxiter
    i = int(np.argmin(fs))
    return finish(obj, "nelder_mead", sim[i], fs[i], None, nit, success, message,
                  hist, path, simplex=sim, **counts)
