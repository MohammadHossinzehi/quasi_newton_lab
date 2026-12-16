"""Line search methods: steepest descent, nonlinear CG, BFGS and L-BFGS.

All four share one loop shape: pick a descent direction p, run a line
search, update. They differ only in how p is chosen, so the shared driver
lives in :func:`_drive` and each method supplies a small direction object.
"""
from __future__ import annotations

import numpy as np

from .line_search import LineSearchError, backtracking, strong_wolfe
from .objective import Objective, finish


# --------------------------------------------------------------------------
# quasi-Newton updates (pure functions, tested directly)
# --------------------------------------------------------------------------

def bfgs_update(H, s, y):
    """BFGS update of the inverse Hessian approximation H.

    H+ = (I - rho s y') H (I - rho y s') + rho s s',   rho = 1 / y's.
    Satisfies the secant equation H+ y = s and stays symmetric positive
    definite whenever y's > 0.
    """
    sy = float(s @ y)
    if sy <= 0:
        raise ValueError("BFGS update needs s'y > 0")
    rho = 1.0 / sy
    Hy = H @ y
    # expanded form avoids two dense n x n products
    return (H - rho * (np.outer(Hy, s) + np.outer(s, Hy))
            + (rho * rho * (y @ Hy) + rho) * np.outer(s, s))


def sr1_update(B, s, y, r=1e-8):
    """Symmetric rank one update of the Hessian approximation B.

    B+ = B + (y - Bs)(y - Bs)' / (y - Bs)'s. Satisfies B+ s = y. Unlike BFGS
    it may become indefinite, which is exactly why it pairs with trust
    regions. Skipped (returns B unchanged) when the denominator is tiny.
    """
    v = y - B @ s
    den = float(v @ s)
    if abs(den) < r * np.linalg.norm(s) * np.linalg.norm(v) or den == 0:
        return B, False
    return B + np.outer(v, v) / den, True


def lbfgs_direction(g, S, Y, gamma):
    """Two-loop recursion: returns -H g for the implicit L-BFGS matrix H with
    initial matrix gamma * I and pairs (S[i], Y[i]) oldest first."""
    q = g.copy()
    k = len(S)
    alpha = np.empty(k)
    rho = np.empty(k)
    for i in range(k - 1, -1, -1):
        rho[i] = 1.0 / (Y[i] @ S[i])
        alpha[i] = rho[i] * (S[i] @ q)
        q -= alpha[i] * Y[i]
    r = gamma * q
    for i in range(k):
        beta = rho[i] * (Y[i] @ r)
        r += S[i] * (alpha[i] - beta)
    return -r


# --------------------------------------------------------------------------
# shared driver
# --------------------------------------------------------------------------

def _drive(obj: Objective, x0, direction, method, gtol, maxiter, line_search,
           c1, c2, store_path):
    obj.reset()
    x = np.array(x0, dtype=float)
    f, g = obj.fg(x)
    hist, path = [f], [x.copy()] if store_path else []
    message, success = "maximum iterations reached", False
    nit = 0
    alpha_prev, f_prev = None, None
    for nit in range(1, maxiter + 1):
        if np.linalg.norm(g, np.inf) <= gtol:
            nit -= 1
            success, message = True, "gradient norm below gtol"
            break
        p = direction.next(x, g)
        gp = float(g @ p)
        if gp >= 0:  # safeguard: restart with steepest descent
            direction.restart()
            p = -g
            gp = float(g @ p)
        a0 = direction.initial_step(g, p, alpha_prev, f, f_prev)
        try:
            if line_search == "wolfe":
                ls = strong_wolfe(obj.fg, x, p, f, g, alpha0=a0, c1=c1, c2=c2)
            else:
                ls = backtracking(obj.fg, x, p, f, g, alpha0=a0, c1=c1)
        except LineSearchError as exc:
            message = f"line search failed: {exc}"
            nit -= 1
            break
        s = ls.alpha * p
        x_new = x + s
        y = ls.g - g
        direction.update(s, y, g, ls.g)
        f_prev, alpha_prev = f, ls.alpha
        x, f, g = x_new, ls.f, ls.g
        hist.append(f)
        if store_path:
            path.append(x.copy())
        if abs(f_prev - f) <= 1e-16 * max(1.0, abs(f)) and np.linalg.norm(s) <= 1e-16 * max(1.0, np.linalg.norm(x)):
            message = "no progress possible (machine precision)"
            success = np.linalg.norm(g, np.inf) <= 1e3 * gtol
            break
    else:
        nit = maxiter
    if np.linalg.norm(g, np.inf) <= gtol:
        success, message = True, "gradient norm below gtol"
    return finish(obj, method, x, f, g, nit, success, message, hist, path,
                  **direction.extra())


class _Steepest:
    def next(self, x, g):
        return -g

    def restart(self):
        pass

    def initial_step(self, g, p, alpha_prev, f, f_prev):
        # Nocedal & Wright (3.60): assume the first order change repeats
        if f_prev is None:
            return min(1.0, 1.0 / max(np.linalg.norm(g), 1e-300))
        a = 1.01 * 2.0 * (f - f_prev) / float(g @ p)
        # near the solution f - f_prev is round-off and can have either sign
        return min(1.0, a) if np.isfinite(a) and a > 0 else (alpha_prev or 1.0)

    def update(self, s, y, g, g_new):
        pass

    def extra(self):
        return {}


class _CG(_Steepest):
    def __init__(self, variant, n, restart_every, powell_restart=True):
        self.variant = variant
        self.powell_restart = powell_restart
        self.d = None
        self.n = n
        self.k = 0
        self.restart_every = restart_every or n
        self.restarts = 0

    def restart(self):
        self.d = None
        self.restarts += 1

    def next(self, x, g):
        if self.d is None:
            self.d = -g
        return self.d

    def update(self, s, y, g, g_new):
        self.k += 1
        if self.k % self.restart_every == 0:
            self.d = None
            self.restarts += 1
            return
        d = self.d if self.d is not None else -g  # a restart used -g
        v = self.variant
        if v == "FR":
            beta = (g_new @ g_new) / (g @ g)
        elif v == "PR+":
            beta = max(0.0, (g_new @ y) / (g @ g))
        elif v == "HS":
            beta = max(0.0, (g_new @ y) / (d @ y))
        elif v == "DY":
            beta = (g_new @ g_new) / (d @ y)
        elif v == "HZ":
            # Hager & Zhang (2005) with their lower bound eta_k
            dy = d @ y
            beta = (y - 2 * d * (y @ y) / dy) @ g_new / dy
            eta = -1.0 / (np.linalg.norm(d) * min(0.01, np.linalg.norm(g)))
            beta = max(beta, eta)
        else:
            raise ValueError(f"unknown CG variant {v!r}")
        self.d = -g_new + beta * d
        # Powell restart: successive gradients far from orthogonal
        if self.powell_restart and abs(g_new @ g) >= 0.2 * (g_new @ g_new):
            self.d = -g_new
            self.restarts += 1

    def extra(self):
        return {"restarts": self.restarts}


class _BFGS(_Steepest):
    def __init__(self, n, scale_initial, H0=None):
        self.H = np.eye(n) if H0 is None else np.array(H0, dtype=float)
        self.first = H0 is None and scale_initial
        self.skipped = 0

    def next(self, x, g):
        return -self.H @ g

    def initial_step(self, g, p, alpha_prev, f, f_prev):
        if alpha_prev is None and self.first:
            return min(1.0, 1.0 / max(np.linalg.norm(g), 1e-300))
        return 1.0  # quasi-Newton steps are well scaled

    def restart(self):
        self.H = np.eye(self.H.shape[0])

    def update(self, s, y, g, g_new):
        sy = s @ y
        if sy <= 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
            self.skipped += 1
            return
        if self.first:
            # Shanno-Phua scaling before the first update (N&W eq. 6.20)
            self.H = (sy / (y @ y)) * np.eye(self.H.shape[0])
            self.first = False
        self.H = bfgs_update(self.H, s, y)

    def extra(self):
        return {"H": self.H, "skipped_updates": self.skipped}


class _LBFGS(_BFGS):
    def __init__(self, n, m, scale):
        self.m = m
        self.S, self.Y = [], []
        self.scale = scale
        self.first = scale
        self.skipped = 0

    def next(self, x, g):
        if not self.S:
            return -g
        if self.scale:
            gamma = (self.S[-1] @ self.Y[-1]) / (self.Y[-1] @ self.Y[-1])
        else:
            gamma = 1.0
        return lbfgs_direction(g, self.S, self.Y, gamma)

    def restart(self):
        self.S, self.Y = [], []

    def update(self, s, y, g, g_new):
        if s @ y <= 1e-10 * np.linalg.norm(s) * np.linalg.norm(y):
            self.skipped += 1
            return
        self.first = False
        self.S.append(s)
        self.Y.append(y)
        if len(self.S) > self.m:
            self.S.pop(0)
            self.Y.pop(0)

    def extra(self):
        return {"memory": len(self.S), "skipped_updates": self.skipped}


# --------------------------------------------------------------------------
# public entry points
# --------------------------------------------------------------------------

def gradient_descent(obj, x0, gtol=1e-6, maxiter=20000, line_search="wolfe",
                     c1=1e-4, c2=0.9, store_path=False):
    return _drive(obj, x0, _Steepest(), "gradient_descent", gtol, maxiter,
                  line_search, c1, c2, store_path)


def nonlinear_cg(obj, x0, variant="PR+", gtol=1e-6, maxiter=20000, c1=1e-4,
                 c2=0.1, restart_every=None, powell_restart=True, store_path=False):
    """Nonlinear conjugate gradient. ``variant`` is one of FR, PR+, HS, DY, HZ.

    CG needs a tighter curvature condition (c2 ~ 0.1) than quasi-Newton
    methods to keep its directions descent directions. Restarts happen every
    ``restart_every`` iterations (default n) and, if ``powell_restart``, when
    consecutive gradients lose orthogonality (Powell 1977).
    """
    n = np.asarray(x0).size
    return _drive(obj, x0, _CG(variant, n, restart_every, powell_restart), f"cg_{variant}", gtol,
                  maxiter, "wolfe", c1, c2, store_path)


def bfgs(obj, x0, gtol=1e-6, maxiter=5000, c1=1e-4, c2=0.9, H0=None,
         scale_initial=True, line_search="wolfe", store_path=False):
    n = np.asarray(x0).size
    return _drive(obj, x0, _BFGS(n, scale_initial, H0), "bfgs", gtol, maxiter,
                  line_search, c1, c2, store_path)


def lbfgs(obj, x0, m=10, gtol=1e-6, maxiter=10000, c1=1e-4, c2=0.9,
          scale=True, store_path=False):
    n = np.asarray(x0).size
    return _drive(obj, x0, _LBFGS(n, m, scale), f"lbfgs_m{m}", gtol, maxiter,
                  "wolfe", c1, c2, store_path)
