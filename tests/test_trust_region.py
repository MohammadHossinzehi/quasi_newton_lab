import numpy as np
import pytest

from quasi_newton_lab import problems as P, trust_region, trust_subproblem as tsp


def _brute_force_2d(g, B, delta, k=1500):
    """Oracle: minimise the model over a dense polar grid of the disc."""
    best = 0.0
    th = np.linspace(0, 2 * np.pi, k, endpoint=False)
    U = np.stack([np.cos(th), np.sin(th)], axis=1)
    for r in np.linspace(0, delta, 400):
        P_ = r * U
        vals = P_ @ g + 0.5 * np.einsum("ij,jk,ik->i", P_, B, P_)
        best = min(best, vals.min())
    return best


@pytest.mark.parametrize("seed", range(25))
def test_exact_solver_matches_brute_force_oracle(seed):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((2, 2))
    B = M + M.T  # often indefinite
    g = rng.standard_normal(2)
    delta = rng.uniform(0.2, 3.0)
    p = tsp.exact(g, B, delta)
    assert np.linalg.norm(p) <= delta * (1 + 1e-9)
    oracle = _brute_force_2d(g, B, delta)
    assert tsp.model(g, B, p) <= oracle + 1e-6


@pytest.mark.parametrize("seed", range(10))
def test_exact_solver_satisfies_more_sorensen_optimality(seed):
    # p* is optimal iff (B + mu I) p = -g, mu >= 0, mu (delta - ||p||) = 0
    # and B + mu I is positive semidefinite.
    rng = np.random.default_rng(100 + seed)
    n = 6
    M = rng.standard_normal((n, n))
    B = M + M.T
    g = rng.standard_normal(n)
    delta = 0.5
    p = tsp.exact(g, B, delta)
    r = -(g + B @ p)
    mu = (r @ p) / (p @ p)
    assert mu >= -1e-8
    assert np.allclose((B + mu * np.eye(n)) @ p, -g, atol=1e-7)
    assert np.linalg.eigvalsh(B + mu * np.eye(n)).min() >= -1e-7
    assert abs(mu * (delta - np.linalg.norm(p))) < 1e-7


def test_exact_solver_handles_the_hard_case():
    # g has no component along the negative curvature direction e1.
    B = np.diag([-1.0, 2.0])
    g = np.array([0.0, 1.0])
    delta = 2.0
    p = tsp.exact(g, B, delta)
    assert np.linalg.norm(p) == pytest.approx(delta)
    assert abs(p[0]) > 1.0          # it must exploit the negative curvature
    assert tsp.model(g, B, p) <= _brute_force_2d(g, B, delta) + 1e-6


def test_exact_solver_returns_newton_step_when_interior():
    B = np.diag([2.0, 5.0])
    g = np.array([1.0, -1.0])
    assert np.allclose(tsp.exact(g, B, 10.0), -np.linalg.solve(B, g))


@pytest.mark.parametrize("seed", range(20))
def test_cheap_solvers_sit_between_cauchy_and_exact(seed):
    rng = np.random.default_rng(seed)
    n = 5
    M = rng.standard_normal((n, n))
    B = M @ M.T + 0.1 * np.eye(n)  # positive definite so dogleg applies
    g = rng.standard_normal(n)
    delta = rng.uniform(0.05, 2.0)
    mc = tsp.model(g, B, tsp.cauchy_point(g, B, delta))
    me = tsp.model(g, B, tsp.exact(g, B, delta))
    for p in (tsp.dogleg(g, B, delta), tsp.steihaug_cg(g, lambda v: B @ v, delta)[0]):
        assert np.linalg.norm(p) <= delta * (1 + 1e-9)
        m = tsp.model(g, B, p)
        assert me - 1e-9 <= m <= mc + 1e-9


def test_steihaug_stops_on_negative_curvature_at_the_boundary():
    B = np.diag([1.0, -3.0, 2.0])
    g = np.array([1.0, 1.0, 1.0])
    p, info = tsp.steihaug_cg(g, lambda v: B @ v, 1.5)
    assert info in ("negative_curvature", "boundary")
    assert np.linalg.norm(p) == pytest.approx(1.5)


def test_steihaug_equals_newton_step_inside_a_large_region():
    rng = np.random.default_rng(1)
    M = rng.standard_normal((6, 6))
    B = M @ M.T + np.eye(6)
    g = rng.standard_normal(6)
    p, info = tsp.steihaug_cg(g, lambda v: B @ v, 1e6, tol=1e-12)
    assert info == "converged"
    assert np.allclose(p, -np.linalg.solve(B, g), atol=1e-8)


def test_dogleg_falls_back_to_cauchy_on_indefinite_model():
    B = np.diag([1.0, -1.0])
    g = np.array([1.0, 1.0])
    assert np.allclose(tsp.dogleg(g, B, 0.7), tsp.cauchy_point(g, B, 0.7))


def test_newton_trust_region_escapes_a_local_maximum():
    # Himmelblau has a local maximum near (-0.271, -0.923). Started there the
    # gradient is tiny and the Hessian negative definite, so a pure Newton
    # step would head for the maximum; the trust region subproblem sees the
    # negative curvature and walks away to one of the four minima.
    prob = P.himmelblau()
    from quasi_newton_lab import newton_cg
    xmax = np.array([-0.270845, -0.923039])
    r = trust_region(prob.objective(), xmax + 1e-9, "exact", "exact", gtol=1e-8)
    assert r.success and r.fun < 1e-12
    assert min(np.linalg.norm(r.x - m) for m in P.HIMMELBLAU_MINIMA) < 1e-6
    r2 = newton_cg(prob.objective(), xmax + 1e-3, gtol=1e-8)
    assert r2.success and r2.fun < 1e-12


def test_newton_has_quadratic_local_convergence():
    prob = P.rosenbrock(2)
    r = trust_region(prob.objective(), prob.x0, "exact", "exact", gtol=1e-13, store_path=True)
    errs = [np.linalg.norm(x - prob.xstar) for x in r.path if np.linalg.norm(x - prob.xstar) > 1e-14]
    # e_{k+1} / e_k^2 stays bounded at the end
    q = [b / a ** 2 for a, b in zip(errs[-4:-1], errs[-3:])]
    assert max(q) < 50


def test_sr1_trust_region_learns_a_quadratic_exactly():
    q = P.quadratic(6, 20.0, seed=3)
    r = trust_region(q.objective(), np.zeros(6), "sr1", "exact", gtol=1e-10)
    assert r.success and np.allclose(r.x, q.xstar, atol=1e-8)


def test_invalid_options_are_rejected():
    q = P.quadratic(3)
    with pytest.raises(ValueError):
        trust_region(q.objective(), np.zeros(3), subproblem="magic")
    with pytest.raises(ValueError):
        trust_region(q.objective(), np.zeros(3), hessian="magic")
