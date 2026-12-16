"""End to end: every method on every problem it is expected to solve."""
import numpy as np
import pytest

from quasi_newton_lab import (Objective, bfgs, gradient_descent, lbfgs, nelder_mead,
                              newton_cg, nonlinear_cg, problems as P, trust_region)
from quasi_newton_lab.bench import format_rows, run

METHODS = {
    "cg_PR+": lambda o, x: nonlinear_cg(o, x, "PR+"),
    "cg_HZ": lambda o, x: nonlinear_cg(o, x, "HZ"),
    "cg_DY": lambda o, x: nonlinear_cg(o, x, "DY"),
    "bfgs": lambda o, x: bfgs(o, x),
    "lbfgs": lambda o, x: lbfgs(o, x, m=5),
    "newton_cg": lambda o, x: newton_cg(o, x),
    "newton_exact": lambda o, x: trust_region(o, x, "exact", "exact"),
    "sr1_exact": lambda o, x: trust_region(o, x, "sr1", "exact"),
    "sr1_steihaug": lambda o, x: trust_region(o, x, "sr1", "steihaug"),
    "bfgs_tr_dogleg": lambda o, x: trust_region(o, x, "bfgs", "dogleg"),
}

PROBLEMS = [P.rosenbrock(2), P.beale(), P.himmelblau(), P.powell_singular(), P.wood(),
            P.quadratic(30, 1e3), P.logistic_regression()]


def _reference_logistic():
    prob = P.logistic_regression()
    return trust_region(prob.objective(), prob.x0, "exact", "exact", gtol=1e-11).fun


LOGISTIC_REF = _reference_logistic()


@pytest.mark.parametrize("prob", PROBLEMS, ids=lambda p: p.name)
@pytest.mark.parametrize("method", sorted(METHODS))
def test_method_converges(method, prob):
    r = METHODS[method](prob.objective(), prob.x0.copy())
    assert r.success, r
    assert r.grad_norm <= 1e-6
    fstar = prob.fstar if prob.fstar is not None else LOGISTIC_REF
    assert r.fun == pytest.approx(fstar, abs=1e-8)
    if prob.xstar is not None and prob.name != "powell_singular":
        assert np.allclose(r.x, prob.xstar, atol=1e-5)
    # history must be monotone for every descent method
    assert all(b <= a + 1e-12 * max(1, abs(a)) for a, b in zip(r.history, r.history[1:]))


def test_chained_rosenbrock_local_minimum_is_found_by_pure_newton():
    # For n >= 4 the chained Rosenbrock function has a second local minimum
    # near x1 = -1. Newton from the standard start falls into it; that is
    # a property of the function, not a bug, and the test documents it.
    prob = P.rosenbrock(20)
    r = trust_region(prob.objective(), prob.x0, "exact", "exact")
    assert r.success and r.fun == pytest.approx(3.98662, abs=1e-4)
    assert np.all(np.linalg.eigvalsh(prob.hess(r.x)) > 0)
    assert r.x[0] < -0.9


def test_steepest_descent_is_slow_but_correct():
    prob = P.rosenbrock(2)
    r = gradient_descent(prob.objective(), prob.x0)
    assert r.success and r.nit > 1000
    assert np.allclose(r.x, 1.0, atol=1e-4)


def test_nelder_mead_finds_minima_without_derivatives():
    prob = P.rosenbrock(2)
    o = prob.objective()
    r = nelder_mead(o, prob.x0)
    assert r.success and np.allclose(r.x, 1.0, atol=1e-6)
    assert o.ngev == 0
    h = nelder_mead(P.himmelblau().objective(), [0.0, 0.0])
    assert min(np.linalg.norm(h.x - m) for m in P.HIMMELBLAU_MINIMA) < 1e-6


def test_finite_difference_gradient_fallback_is_counted():
    prob = P.beale()
    o = Objective(prob.f, name="beale_no_grad")
    r = bfgs(o, prob.x0, gtol=1e-5)
    assert r.success and np.allclose(r.x, prob.xstar, atol=1e-4)
    assert r.ngev == 0 and r.nfev > 4 * r.nit


def test_evaluation_counters_are_exact():
    calls = {"f": 0, "g": 0}
    prob = P.rosenbrock(2)

    def f(x):
        calls["f"] += 1
        return prob.f(x)

    def g(x):
        calls["g"] += 1
        return prob.grad(x)

    r = bfgs(Objective(f, g), prob.x0)
    assert (r.nfev, r.ngev) == (calls["f"], calls["g"])


def test_benchmark_runs_and_formats():
    rows = run(["beale"], ["bfgs", "newton_cg_tr"])
    assert len(rows) == 2 and all(r[2] for r in rows)
    md = format_rows(rows, markdown=True)
    assert md.startswith("| problem") and md.count("\n") == 3
