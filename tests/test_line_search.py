import numpy as np
import pytest

from quasi_newton_lab import LineSearchError, backtracking, problems as P, strong_wolfe
from quasi_newton_lab.line_search import cubic_min


def _fg(prob):
    return lambda z: (prob.f(z), prob.grad(z))


CASES = [P.rosenbrock(2), P.rosenbrock(10), P.beale(), P.wood(), P.logistic_regression(100, 5)]


@pytest.mark.parametrize("prob", CASES, ids=lambda p: p.name)
@pytest.mark.parametrize("c2", [0.9, 0.5, 0.1])
@pytest.mark.parametrize("alpha0", [1e-3, 1.0, 50.0])
def test_strong_wolfe_conditions_hold(prob, c2, alpha0):
    rng = np.random.default_rng(3)
    c1 = 1e-4
    for _ in range(4):
        x = prob.x0 + 0.5 * rng.standard_normal(prob.n)
        f0, g0 = prob.f(x), prob.grad(x)
        p = -g0 + 0.3 * np.linalg.norm(g0) * rng.standard_normal(prob.n) / np.sqrt(prob.n)
        if g0 @ p >= 0:
            p = -g0
        r = strong_wolfe(_fg(prob), x, p, f0, g0, alpha0=alpha0, c1=c1, c2=c2, approx_eps=0)
        assert r.wolfe
        d0 = g0 @ p
        assert r.f <= f0 + c1 * r.alpha * d0
        assert abs(r.g @ p) <= c2 * abs(d0) * (1 + 1e-12)
        assert r.f == prob.f(x + r.alpha * p)


def test_cubic_interpolation_is_exact_on_a_quadratic():
    q = P.quadratic(12, 300.0, seed=5)
    x = np.zeros(12)
    f0, g0 = q.f(x), q.grad(x)
    p = -g0
    exact = -(g0 @ p) / (p @ q.A @ p)
    r = strong_wolfe(_fg(q), x, p, f0, g0, alpha0=10 * exact, c1=1e-8, c2=1e-6)
    assert r.alpha == pytest.approx(exact, rel=1e-9)
    assert r.nfev <= 3


def test_cubic_min_recovers_known_cubic_minimiser():
    # phi(a) = (a-1)^2 (a+2) has a local minimum at a = 1
    phi = lambda a: (a - 1) ** 2 * (a + 2)
    dphi = lambda a: 2 * (a - 1) * (a + 2) + (a - 1) ** 2
    assert cubic_min(0.0, phi(0.0), dphi(0.0), 3.0, phi(3.0), dphi(3.0)) == pytest.approx(1.0)


def test_rejects_ascent_direction_and_bad_parameters():
    q = P.quadratic(4)
    x = np.ones(4)
    g = q.grad(x)
    with pytest.raises(LineSearchError):
        strong_wolfe(_fg(q), x, g, q.f(x), g)
    with pytest.raises(LineSearchError):
        backtracking(_fg(q), x, g, q.f(x), g)
    with pytest.raises(ValueError):
        strong_wolfe(_fg(q), x, -g, q.f(x), g, c1=0.5, c2=0.4)


def test_backtracking_satisfies_armijo_and_interpolates():
    prob = P.rosenbrock(2)
    x = prob.x0
    f0, g0 = prob.f(x), prob.grad(x)
    r = backtracking(_fg(prob), x, -g0, f0, g0, alpha0=1.0)
    assert r.f <= f0 + 1e-4 * r.alpha * (g0 @ -g0)
    # interpolation needs far fewer trials than the ~14 halvings blind
    # bisection would take from alpha = 1 on this badly scaled problem
    assert r.nfev <= 6


def test_survives_infinite_function_values():
    def fg(z):
        if z[0] > 2:
            return np.inf, np.array([np.inf])
        return float((z[0] - 1.5) ** 2), np.array([2 * (z[0] - 1.5)])
    x = np.array([0.0])
    f0, g0 = fg(x)
    r = strong_wolfe(fg, x, np.array([1.0]), f0, g0, alpha0=100.0)
    assert 0 < r.alpha < 2 and r.f < f0


def test_search_still_makes_progress_deep_in_the_round_off_regime():
    # Close to the minimiser of a badly scaled quadratic, f differences are
    # comparable to round-off. With the approximate Wolfe fallback enabled the
    # search must still return a step that satisfies the curvature condition
    # and reduces the gradient. (The end to end effect, CG stalling without
    # the fallback, is covered by the benchmark and test_convergence.)
    q = P.quadratic(30, 1e3)
    x = q.xstar + 1e-7 * np.random.default_rng(0).standard_normal(30)
    f0, g0 = q.f(x), q.grad(x)
    p = -g0
    r = strong_wolfe(_fg(q), x, p, f0, g0, alpha0=1.0, c2=0.1)
    assert abs(r.g @ p) <= 0.1 * abs(g0 @ p)
    assert np.linalg.norm(q.grad(x + r.alpha * p)) < np.linalg.norm(g0)
