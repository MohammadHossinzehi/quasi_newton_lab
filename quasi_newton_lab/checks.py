"""Derivative checks by central differences.

Wrong gradients are the single most common reason an optimiser "does not
converge", so every problem in this package is checked with these.
"""
from __future__ import annotations

import numpy as np


def check_gradient(f, grad, x, h=1e-6):
    """Max relative error between grad(x) and a central difference gradient."""
    x = np.asarray(x, dtype=float)
    g = np.asarray(grad(x), dtype=float)
    fd = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        fd[i] = (f(x + e) - f(x - e)) / (2 * e[i])
    return float(np.max(np.abs(g - fd)) / max(1.0, np.max(np.abs(fd))))


def check_hessian(grad, hess, x, h=1e-6):
    """Max relative error between hess(x) and central differences of grad."""
    x = np.asarray(x, dtype=float)
    H = np.asarray(hess(x), dtype=float)
    fd = np.empty_like(H)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * max(1.0, abs(x[i]))
        fd[:, i] = (grad(x + e) - grad(x - e)) / (2 * e[i])
    asym = float(np.max(np.abs(H - H.T)))
    return float(np.max(np.abs(H - fd)) / max(1.0, np.max(np.abs(fd)))), asym
