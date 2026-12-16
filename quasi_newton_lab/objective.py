"""Objective wrapper and result container shared by every optimiser.

Every method in this package talks to the problem through :class:`Objective`,
which counts function, gradient and Hessian evaluations. Counting is the
honest way to compare optimisers: iteration counts alone hide the fact that a
trust region iteration and a line search iteration cost very different
amounts of work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


class Objective:
    """A smooth function with optional derivatives and evaluation counters.

    Parameters
    ----------
    f : callable
        ``f(x) -> float``.
    grad : callable, optional
        ``grad(x) -> ndarray``. When omitted, central differences are used
        (and counted as ``2n`` function evaluations).
    hess : callable, optional
        ``hess(x) -> ndarray`` of shape ``(n, n)``.
    """

    def __init__(self, f: Callable, grad: Optional[Callable] = None,
                 hess: Optional[Callable] = None, name: str = "objective"):
        self._f = f
        self._g = grad
        self._h = hess
        self.name = name
        self.nfev = 0
        self.ngev = 0
        self.nhev = 0

    def reset(self) -> None:
        self.nfev = self.ngev = self.nhev = 0

    @property
    def has_hessian(self) -> bool:
        return self._h is not None

    def f(self, x: np.ndarray) -> float:
        self.nfev += 1
        return float(self._f(x))

    def grad(self, x: np.ndarray) -> np.ndarray:
        if self._g is None:
            return self._fd_grad(x)
        self.ngev += 1
        return np.asarray(self._g(x), dtype=float)

    def fg(self, x: np.ndarray):
        return self.f(x), self.grad(x)

    def hess(self, x: np.ndarray) -> np.ndarray:
        if self._h is None:
            raise ValueError(f"{self.name} has no analytic Hessian")
        self.nhev += 1
        return np.asarray(self._h(x), dtype=float)

    def _fd_grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        g = np.empty_like(x)
        for i in range(x.size):
            h = 1e-6 * max(1.0, abs(x[i]))
            e = np.zeros_like(x)
            e[i] = h
            g[i] = (self.f(x + e) - self.f(x - e)) / (2 * h)
        return g


@dataclass
class OptimizeResult:
    """What every optimiser returns."""

    x: np.ndarray
    fun: float
    grad_norm: float
    nit: int
    nfev: int
    ngev: int
    nhev: int
    success: bool
    message: str
    method: str
    history: list = field(default_factory=list)   # objective value per iteration
    path: list = field(default_factory=list)      # iterate per iteration
    extra: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"OptimizeResult(method={self.method!r}, success={self.success}, "
                f"fun={self.fun:.6g}, |g|={self.grad_norm:.2e}, nit={self.nit}, "
                f"nfev={self.nfev}, ngev={self.ngev}, nhev={self.nhev}, "
                f"message={self.message!r})")


def finish(obj: Objective, method: str, x, f, g, nit, success, message,
           history, path, **extra) -> OptimizeResult:
    gn = float(np.linalg.norm(g, np.inf)) if g is not None else float("nan")
    return OptimizeResult(x=np.array(x, dtype=float), fun=float(f), grad_norm=gn,
                          nit=nit, nfev=obj.nfev, ngev=obj.ngev, nhev=obj.nhev,
                          success=success, message=message, method=method,
                          history=history, path=path, extra=extra)
