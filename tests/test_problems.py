import numpy as np
import pytest

from quasi_newton_lab import check_gradient, check_hessian, problems as P

ALL = [P.rosenbrock(2), P.rosenbrock(7), P.beale(), P.himmelblau(), P.powell_singular(),
       P.wood(), P.quadratic(8, 50.0), P.logistic_regression(120, 6)]


@pytest.mark.parametrize("prob", ALL, ids=lambda p: p.name)
def test_gradient_matches_central_differences(prob):
    rng = np.random.default_rng(42)
    for _ in range(5):
        x = prob.x0 + rng.standard_normal(prob.n)
        assert check_gradient(prob.f, prob.grad, x) < 1e-6


@pytest.mark.parametrize("prob", ALL, ids=lambda p: p.name)
def test_hessian_matches_central_differences_and_is_symmetric(prob):
    rng = np.random.default_rng(7)
    for _ in range(5):
        x = prob.x0 + rng.standard_normal(prob.n)
        err, asym = check_hessian(prob.grad, prob.hess, x)
        assert err < 1e-5
        assert asym == 0.0


@pytest.mark.parametrize("prob", [p for p in ALL if p.xstar is not None], ids=lambda p: p.name)
def test_known_minimiser_is_stationary_with_known_value(prob):
    assert np.linalg.norm(prob.grad(prob.xstar)) < 1e-9
    assert prob.f(prob.xstar) == pytest.approx(prob.fstar, abs=1e-12)


def test_himmelblau_tabulated_minima_are_minima():
    p = P.himmelblau()
    for m in P.HIMMELBLAU_MINIMA:
        assert p.f(m) < 1e-20
        assert np.all(np.linalg.eigvalsh(p.hess(m)) > 0)


def test_powell_singular_hessian_is_singular_at_solution():
    p = P.powell_singular()
    ev = np.linalg.eigvalsh(p.hess(np.zeros(4)))
    assert abs(ev[0]) < 1e-12 and abs(ev[1]) < 1e-12


def test_logistic_loss_is_stable_for_huge_margins():
    p = P.logistic_regression(50, 4)
    w = np.full(4, 1e4)
    assert np.isfinite(p.f(w)) and np.all(np.isfinite(p.grad(w)))
