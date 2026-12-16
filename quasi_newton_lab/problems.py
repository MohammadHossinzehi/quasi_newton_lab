"""Test problems with analytic gradients and Hessians.

Most classic test functions are sums of squared residuals, so they are built
from residuals ``r(x)``, the Jacobian ``J(x)`` and the residual Hessians:

    f = sum r_i^2,   grad = 2 J^T r,   hess = 2 (J^T J + sum r_i H_i)

Writing them this way keeps the derivative code short and makes it obvious
where each term comes from. The test suite checks every gradient and Hessian
against central differences anyway.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .objective import Objective


@dataclass
class Problem:
    name: str
    f: Callable
    grad: Callable
    hess: Callable
    x0: np.ndarray
    fstar: Optional[float] = None
    xstar: Optional[np.ndarray] = None

    def objective(self) -> Objective:
        return Objective(self.f, self.grad, self.hess, name=self.name)

    @property
    def n(self) -> int:
        return self.x0.size


def _least_squares(residuals: Callable, jacobian: Callable, res_hessians: Callable):
    def f(x):
        r = residuals(x)
        return float(r @ r)

    def grad(x):
        return 2.0 * jacobian(x).T @ residuals(x)

    def hess(x):
        r, J = residuals(x), jacobian(x)
        H = J.T @ J
        for ri, Hi in zip(r, res_hessians(x)):
            H = H + ri * Hi
        return 2.0 * H

    return f, grad, hess


# --------------------------------------------------------------------------
# Rosenbrock (chained, any n >= 2). Vectorised: tridiagonal Hessian.
# --------------------------------------------------------------------------

def rosenbrock(n: int = 2) -> Problem:
    if n < 2:
        raise ValueError("Rosenbrock needs n >= 2")

    def f(x):
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))

    def grad(x):
        g = np.zeros_like(x, dtype=float)
        t = x[1:] - x[:-1] ** 2
        g[:-1] += -400.0 * x[:-1] * t - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * t
        return g

    def hess(x):
        H = np.zeros((n, n))
        d = np.zeros(n)
        d[:-1] += 1200.0 * x[:-1] ** 2 - 400.0 * x[1:] + 2.0
        d[1:] += 200.0
        H[np.arange(n), np.arange(n)] = d
        off = -400.0 * x[:-1]
        H[np.arange(n - 1), np.arange(1, n)] = off
        H[np.arange(1, n), np.arange(n - 1)] = off
        return H

    x0 = np.tile([-1.2, 1.0], n // 2 + 1)[:n].astype(float)
    return Problem(f"rosenbrock{n}", f, grad, hess, x0, 0.0, np.ones(n))


# --------------------------------------------------------------------------
# Beale (2D): narrow curved valley, flat plateau.
# --------------------------------------------------------------------------

def beale() -> Problem:
    c = np.array([1.5, 2.25, 2.625])

    def res(x):
        a, b = x
        return np.array([c[k] - a + a * b ** (k + 1) for k in range(3)])

    def jac(x):
        a, b = x
        return np.array([[b ** (k + 1) - 1.0, (k + 1) * a * b ** k] for k in range(3)])

    def rh(x):
        a, b = x
        out = []
        for k in range(3):
            p = k + 1
            d_ab = p * b ** k
            d_bb = p * k * a * b ** (k - 1) if k >= 1 else 0.0
            out.append(np.array([[0.0, d_ab], [d_ab, d_bb]]))
        return out

    f, g, h = _least_squares(res, jac, rh)
    return Problem("beale", f, g, h, np.array([1.0, 1.0]), 0.0, np.array([3.0, 0.5]))


# --------------------------------------------------------------------------
# Himmelblau (2D): four global minima, a local maximum, saddles.
# --------------------------------------------------------------------------

HIMMELBLAU_MINIMA = np.array([
    [3.0, 2.0],
    [-2.805118086952745, 3.131312518250573],
    [-3.779310253377747, -3.283185991286170],
    [3.584428340330492, -1.848126526964404],
])


def himmelblau(x0=(-1.0, 0.5)) -> Problem:
    def res(x):
        a, b = x
        return np.array([a * a + b - 11.0, a + b * b - 7.0])

    def jac(x):
        a, b = x
        return np.array([[2 * a, 1.0], [1.0, 2 * b]])

    def rh(x):
        return [np.array([[2.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 2.0]])]

    f, g, h = _least_squares(res, jac, rh)
    return Problem("himmelblau", f, g, h, np.array(x0, dtype=float), 0.0, None)


# --------------------------------------------------------------------------
# Powell singular (4D): Hessian is singular at the solution x* = 0.
# --------------------------------------------------------------------------

def powell_singular() -> Problem:
    s5, s10 = np.sqrt(5.0), np.sqrt(10.0)

    def res(x):
        a, b, c, d = x
        return np.array([a + 10 * b, s5 * (c - d), (b - 2 * c) ** 2, s10 * (a - d) ** 2])

    def jac(x):
        a, b, c, d = x
        u, v = b - 2 * c, a - d
        return np.array([
            [1.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, s5, -s5],
            [0.0, 2 * u, -4 * u, 0.0],
            [2 * s10 * v, 0.0, 0.0, -2 * s10 * v],
        ])

    def rh(x):
        z = np.zeros((4, 4))
        H3 = np.zeros((4, 4))
        H3[np.ix_([1, 2], [1, 2])] = [[2.0, -4.0], [-4.0, 8.0]]
        H4 = np.zeros((4, 4))
        H4[np.ix_([0, 3], [0, 3])] = 2 * s10 * np.array([[1.0, -1.0], [-1.0, 1.0]])
        return [z, z, H3, H4]

    f, g, h = _least_squares(res, jac, rh)
    return Problem("powell_singular", f, g, h, np.array([3.0, -1.0, 0.0, 1.0]),
                   0.0, np.zeros(4))


# --------------------------------------------------------------------------
# Wood (4D): two coupled Rosenbrock valleys; has a nearby stationary point.
# --------------------------------------------------------------------------

def wood() -> Problem:
    s90, s10 = np.sqrt(90.0), np.sqrt(10.0)

    def res(x):
        a, b, c, d = x
        return np.array([10 * (b - a * a), 1 - a, s90 * (d - c * c), 1 - c,
                         s10 * (b + d - 2), (b - d) / s10])

    def jac(x):
        a, b, c, d = x
        return np.array([
            [-20 * a, 10, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, -2 * s90 * c, s90],
            [0, 0, -1, 0],
            [0, s10, 0, s10],
            [0, 1 / s10, 0, -1 / s10],
        ], dtype=float)

    def rh(x):
        z = np.zeros((4, 4))
        H1 = z.copy(); H1[0, 0] = -20.0
        H3 = z.copy(); H3[2, 2] = -2 * s90
        return [H1, z, H3, z, z, z]

    f, g, h = _least_squares(res, jac, rh)
    return Problem("wood", f, g, h, np.array([-3.0, -1.0, -3.0, -1.0]), 0.0, np.ones(4))


# --------------------------------------------------------------------------
# Convex quadratic 0.5 x'Ax - b'x with a chosen condition number.
# --------------------------------------------------------------------------

def quadratic(n: int = 10, cond: float = 100.0, seed: int = 0) -> Problem:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.geomspace(1.0, cond, n)
    A = (Q * eig) @ Q.T
    A = 0.5 * (A + A.T)
    b = rng.standard_normal(n)
    xs = np.linalg.solve(A, b)

    def f(x):
        return float(0.5 * x @ A @ x - b @ x)

    def grad(x):
        return A @ x - b

    def hess(x):
        return A.copy()

    p = Problem(f"quadratic{n}_k{int(cond)}", f, grad, hess, np.zeros(n),
                float(-0.5 * b @ xs), xs)
    p.A, p.b = A, b
    return p


# --------------------------------------------------------------------------
# L2 regularised logistic regression on synthetic data (the "real" problem).
# --------------------------------------------------------------------------

def logistic_regression(m: int = 400, d: int = 20, lam: float = 1e-2,
                        seed: int = 1) -> Problem:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((m, d))
    X[:, 1:] *= np.geomspace(1.0, 10.0, d - 1)  # mild ill-conditioning
    w_true = rng.standard_normal(d)
    y = np.where(rng.random(m) < 1 / (1 + np.exp(-X @ w_true / 3)), 1.0, -1.0)

    def f(w):
        z = y * (X @ w)
        return float(np.mean(np.logaddexp(0.0, -z)) + 0.5 * lam * w @ w)

    def grad(w):
        z = y * (X @ w)
        s = 0.5 * (1.0 - np.tanh(0.5 * z))  # sigmoid(-z), overflow free
        return -(X.T @ (y * s)) / m + lam * w

    def hess(w):
        z = y * (X @ w)
        s = 0.5 * (1.0 - np.tanh(0.5 * z))
        D = s * (1.0 - s)
        H = (X.T * D) @ X / m + lam * np.eye(d)
        return 0.5 * (H + H.T)

    return Problem(f"logistic{m}x{d}", f, grad, hess, np.zeros(d), None, None)


def suite():
    """The standard benchmark set used by the CLI and the convergence tests."""
    return [rosenbrock(2), rosenbrock(20), beale(), himmelblau(), powell_singular(),
            wood(), quadratic(30, 1e3), logistic_regression()]
