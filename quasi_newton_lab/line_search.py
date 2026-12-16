"""Line searches.

* :func:`backtracking` enforces only the Armijo (sufficient decrease)
  condition, using safeguarded quadratic then cubic interpolation instead of
  blind halving.
* :func:`strong_wolfe` is the bracketing + zoom algorithm of Nocedal and
  Wright (Algorithms 3.5 and 3.6) with safeguarded cubic interpolation. It
  returns a step satisfying

      f(x + a p) <= f(x) + c1 a g'p            (sufficient decrease)
      |g(x + a p)'p| <= c2 |g'p|               (strong curvature)

  The curvature condition is what guarantees ``s'y > 0`` and so keeps BFGS
  and L-BFGS updates positive definite.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class LineSearchError(RuntimeError):
    pass


@dataclass
class LineSearchResult:
    alpha: float
    f: float
    g: np.ndarray
    nfev: int
    wolfe: bool  # True if the strong Wolfe conditions were certified


def cubic_min(a, fa, da, b, fb, db):
    """Minimiser of the cubic interpolating f and f' at a and b, or None."""
    if a == b:
        return None
    d1 = da + db - 3.0 * (fa - fb) / (a - b)
    rad = d1 * d1 - da * db
    if not np.isfinite(rad) or rad < 0:
        return None
    d2 = np.copysign(np.sqrt(rad), b - a)
    den = db - da + 2.0 * d2
    if den == 0 or not np.isfinite(den):
        return None
    t = b - (b - a) * (db + d2 - d1) / den
    return t if np.isfinite(t) else None


def quad_min(a, fa, da, b, fb):
    """Minimiser of the quadratic matching f(a), f'(a) and f(b), or None."""
    den = 2.0 * (fb - fa - da * (b - a))
    if den <= 0:
        return None
    return a - da * (b - a) ** 2 / den


def backtracking(fg, x, p, f0, g0, alpha0=1.0, c1=1e-4, maxiter=60,
                 shrink_bounds=(0.1, 0.5)) -> LineSearchResult:
    """Armijo backtracking with interpolation. ``fg(x) -> (f, g)``."""
    d0 = float(g0 @ p)
    if d0 >= 0:
        raise LineSearchError("search direction is not a descent direction")
    lo_frac, hi_frac = shrink_bounds
    a, a_prev, f_prev = alpha0, None, None
    for k in range(1, maxiter + 1):
        fa, ga = fg(x + a * p)
        if np.isfinite(fa) and fa <= f0 + c1 * a * d0:
            return LineSearchResult(a, fa, ga, k, wolfe=False)
        if a_prev is None or not np.isfinite(fa):
            t = quad_min(0.0, f0, d0, a, fa) if np.isfinite(fa) else None
        else:
            # cubic through f(0), f'(0), f(a), f(a_prev)
            t = _cubic3(f0, d0, a, fa, a_prev, f_prev)
        if t is None or not np.isfinite(t):
            t = 0.5 * a
        t = min(max(t, lo_frac * a), hi_frac * a)
        a_prev, f_prev, a = a, fa, t
    raise LineSearchError("backtracking failed to find sufficient decrease")


def _cubic3(f0, d0, a, fa, b, fb):
    """Minimiser of the cubic with phi(0)=f0, phi'(0)=d0, phi(a)=fa, phi(b)=fb."""
    if a == b or a == 0 or b == 0:
        return None
    ra = fa - f0 - d0 * a
    rb = fb - f0 - d0 * b
    den = a * a * b * b * (a - b)
    A = (b * b * ra - a * a * rb) / den
    B = (-b ** 3 * ra + a ** 3 * rb) / den
    if A == 0:
        return -d0 / (2 * B) if B > 0 else None
    rad = B * B - 3 * A * d0
    if rad < 0:
        return None
    return (-B + np.sqrt(rad)) / (3 * A)


def strong_wolfe(fg, x, p, f0, g0, alpha0=1.0, c1=1e-4, c2=0.9,
                 alpha_max=1e10, maxiter=50, approx_eps=1e-10) -> LineSearchResult:
    """Strong Wolfe line search (Nocedal & Wright, Alg. 3.5 + 3.6).

    Close to a minimiser the Armijo test compares two values of f that agree
    to nearly all their digits, and round-off can make every step look like
    an increase. Following Hager and Zhang (2005) we then also accept an
    *approximate Wolfe* step: f may rise by at most ``approx_eps * (1+|f0|)``
    provided the derivative conditions, which are evaluated accurately, hold:

        |phi'(a)| <= c2 |phi'(0)|   and   phi'(a) <= (1 - 2 c1) |phi'(0)|

    Pass ``approx_eps=0`` for the textbook algorithm.
    """
    if not 0 < c1 < c2 < 1:
        raise ValueError("need 0 < c1 < c2 < 1")
    d0 = float(g0 @ p)
    if d0 >= 0:
        raise LineSearchError("search direction is not a descent direction")

    nfev = 0

    def phi(a):
        nonlocal nfev
        nfev += 1
        fa, ga = fg(x + a * p)
        return fa, ga, float(ga @ p)

    def armijo(a, fa):
        return fa <= f0 + c1 * a * d0

    eps_f = approx_eps * (1.0 + abs(f0))

    def approx_ok(fa, da):
        return (approx_eps > 0 and np.isfinite(fa) and fa <= f0 + eps_f
                and abs(da) <= -c2 * d0 and da <= -(1 - 2 * c1) * d0)

    def noisy(fa):
        # f is indistinguishable from f0 at this precision: trust f' instead
        return (approx_eps > 0 and np.isfinite(fa) and not armijo_flag[0]
                and abs(fa - f0) <= eps_f)

    armijo_flag = [False]

    def classify(a, fa):
        armijo_flag[0] = bool(np.isfinite(fa) and armijo(a, fa))
        return noisy(fa)

    def zoom(lo, f_lo, g_lo, d_lo, hi, f_hi, d_hi, lo_noisy=False, hi_noisy=False):
        # Invariant: lo is acceptable so far (sufficient decrease, or inside
        # the noise band) and (hi - lo) * d_lo < 0, so a minimiser of phi
        # lies between lo and hi.
        for _ in range(maxiter):
            width = hi - lo
            if abs(width) <= 1e-14 * max(1.0, abs(lo)):
                break
            if lo_noisy or hi_noisy or not np.isfinite(f_hi):
                # derivative secant: f values are untrustworthy here
                t = lo - d_lo * width / (d_hi - d_lo) if d_hi != d_lo and np.isfinite(d_hi) else None
            else:
                t = cubic_min(lo, f_lo, d_lo, hi, f_hi, d_hi)
            left, right = min(lo, hi), max(lo, hi)
            margin = 0.1 * abs(width)
            if t is None or not np.isfinite(t) or not (left + margin <= t <= right - margin):
                t = lo + 0.5 * width
            ft, gt, dt = phi(t)
            if classify(t, ft):
                if approx_ok(ft, dt):
                    return LineSearchResult(t, ft, gt, nfev, False)
                if dt * (hi - lo) >= 0:
                    hi, f_hi, d_hi, hi_noisy = t, ft, dt, True
                else:
                    lo, f_lo, g_lo, d_lo, lo_noisy = t, ft, gt, dt, True
                continue
            if not armijo_flag[0] or ft >= f_lo:
                hi, f_hi, d_hi, hi_noisy = t, ft, dt, False
            else:
                if abs(dt) <= -c2 * d0:
                    return LineSearchResult(t, ft, gt, nfev, True)
                if dt * (hi - lo) >= 0:
                    hi, f_hi, d_hi, hi_noisy = lo, f_lo, d_lo, lo_noisy
                lo, f_lo, g_lo, d_lo, lo_noisy = t, ft, gt, dt, False
        if lo > 0 and f_lo <= f0 + (eps_f if approx_eps > 0 else 0.0):
            # Interval collapsed (usually at machine precision): return the best
            # acceptable point found, flagged as not certified Wolfe.
            return LineSearchResult(lo, f_lo, g_lo, nfev, False)
        raise LineSearchError("zoom failed to find an acceptable step")

    a_prev, f_prev, g_prev, d_prev, prev_noisy = 0.0, f0, g0, d0, False
    a = float(alpha0)
    if not (np.isfinite(a) and a > 0):
        raise ValueError("alpha0 must be a positive finite number")
    for i in range(maxiter):
        fa, ga, da = phi(a)
        if classify(a, fa):
            if approx_ok(fa, da):
                return LineSearchResult(a, fa, ga, nfev, False)
            if da >= 0:
                return zoom(a_prev, f_prev, g_prev, d_prev, a, fa, da, prev_noisy, True)
            a_prev, f_prev, g_prev, d_prev, prev_noisy = a, fa, ga, da, True
            a = min(2.0 * a, alpha_max)
            continue
        if not armijo_flag[0] or (i > 0 and not prev_noisy and fa >= f_prev):
            return zoom(a_prev, f_prev, g_prev, d_prev, a, fa, da, prev_noisy, False)
        if abs(da) <= -c2 * d0:
            return LineSearchResult(a, fa, ga, nfev, True)
        if da >= 0:
            return zoom(a, fa, ga, da, a_prev, f_prev, d_prev, False, prev_noisy)
        a_prev, f_prev, g_prev, d_prev, prev_noisy = a, fa, ga, da, False
        if a >= alpha_max:
            break
        # extrapolate with a cubic, but at least double and at most x10
        t = cubic_min(0.0, f0, d0, a, fa, da)
        a = min(max(2.0 * a, t if t is not None and t > a else 2.0 * a), 10.0 * a, alpha_max)
    raise LineSearchError("strong Wolfe search did not bracket a step")
