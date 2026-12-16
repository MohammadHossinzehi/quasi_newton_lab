import numpy as np
import pytest

from quasi_newton_lab import (bfgs, bfgs_update, lbfgs, lbfgs_direction, nonlinear_cg,
                              problems as P, sr1_update)


def _spd(n, seed):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    return M @ M.T + n * np.eye(n)


def test_bfgs_update_secant_symmetry_and_positive_definiteness():
    rng = np.random.default_rng(0)
    H = _spd(6, 1)
    for _ in range(50):
        s = rng.standard_normal(6)
        y = s + 0.5 * rng.standard_normal(6)
        if s @ y <= 0:
            continue
        H = bfgs_update(H, s, y)
        assert np.allclose(H @ y, s, atol=1e-8 * max(1, np.abs(s).max()))
        assert np.allclose(H, H.T, atol=1e-10 * np.abs(H).max())
        assert np.linalg.eigvalsh(H).min() > 0


def test_bfgs_update_refuses_negative_curvature_pair():
    with pytest.raises(ValueError):
        bfgs_update(np.eye(2), np.array([1.0, 0]), np.array([-1.0, 0]))


def test_sr1_update_secant_and_hereditary_on_quadratics():
    # SR1 on a quadratic with linearly independent steps recovers A exactly
    # after n updates, without any line search (N&W Theorem 6.1).
    A = _spd(5, 2)
    A[0, 0] -= 30  # make it indefinite: SR1 does not care
    B = np.eye(5)
    rng = np.random.default_rng(4)
    for _ in range(5):
        s = rng.standard_normal(5)
        B, ok = sr1_update(B, s, A @ s)
        assert ok
        assert np.allclose(B @ s, A @ s)
    assert np.allclose(B, A, atol=1e-8)


def test_sr1_skips_when_denominator_vanishes():
    B = np.eye(2)
    s = np.array([1.0, 0.0])
    B2, ok = sr1_update(B, s, B @ s)  # y = Bs -> v = 0
    assert not ok and B2 is B


def test_two_loop_recursion_equals_dense_bfgs_matrix():
    rng = np.random.default_rng(9)
    n, k, gamma = 7, 5, 0.37
    S, Y = [], []
    H = gamma * np.eye(n)
    for _ in range(k):
        s = rng.standard_normal(n)
        y = s + 0.3 * rng.standard_normal(n)
        S.append(s)
        Y.append(y)
        H = bfgs_update(H, s, y)
    g = rng.standard_normal(n)
    assert np.allclose(lbfgs_direction(g, S, Y, gamma), -H @ g)


def test_bfgs_with_exact_line_search_terminates_in_n_steps_and_learns_inverse_hessian():
    # Quadratic termination (N&W Theorem 6.4): with exact line searches and
    # H0 = I, BFGS reaches the minimiser in at most n steps and H_n = A^-1.
    n = 6
    q = P.quadratic(n, 40.0, seed=11)
    r = bfgs(q.objective(), np.ones(n), gtol=1e-10, c1=1e-12, c2=1e-10, scale_initial=False)
    assert r.success and r.nit <= n + 1
    assert np.allclose(r.x, q.xstar, atol=1e-8)
    assert np.allclose(r.extra["H"], np.linalg.inv(q.A), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("variant", ["FR", "PR+", "HS", "DY", "HZ"])
def test_nonlinear_cg_reduces_to_linear_cg_on_quadratics(variant):
    # With exact line searches every variant generates the linear CG
    # iterates, so the n-th iterate is the minimiser (up to round-off).
    n = 8
    q = P.quadratic(n, 100.0, seed=2)
    r = nonlinear_cg(q.objective(), np.zeros(n), variant, gtol=1e-9, c1=1e-12, c2=1e-10,
                     restart_every=10 ** 9, powell_restart=False, store_path=True)
    assert r.success
    assert np.allclose(r.path[n], q.xstar, atol=1e-6)
    assert r.history[n] - q.fstar < 1e-12
    assert r.history[n - 1] - q.fstar > 1e-8  # ...and not earlier: no luck involved


def test_lbfgs_with_full_memory_reproduces_bfgs_iterates():
    prob = P.rosenbrock(2)
    a = bfgs(prob.objective(), prob.x0, scale_initial=False, maxiter=15, store_path=True)
    b = lbfgs(prob.objective(), prob.x0, m=100, scale=False, maxiter=15, store_path=True)
    assert len(a.path) == len(b.path)
    for xa, xb in zip(a.path, b.path):
        assert np.allclose(xa, xb, rtol=1e-7, atol=1e-9)


def test_lbfgs_memory_is_bounded():
    prob = P.rosenbrock(20)
    r = lbfgs(prob.objective(), prob.x0, m=3)
    assert r.success and r.extra["memory"] <= 3


def test_bfgs_skips_updates_rather_than_losing_positive_definiteness_with_armijo_only():
    # Backtracking does not enforce curvature, so s'y can be <= 0. The
    # implementation must skip those updates and still converge.
    prob = P.rosenbrock(2)
    r = bfgs(prob.objective(), prob.x0, line_search="armijo", maxiter=2000)
    assert r.success
    assert np.linalg.eigvalsh(r.extra["H"]).min() > 0


def test_superlinear_convergence_of_bfgs():
    # The last few error ratios ||x_{k+1}-x*|| / ||x_k-x*|| must go to zero.
    prob = P.rosenbrock(2)
    r = bfgs(prob.objective(), prob.x0, gtol=1e-12, store_path=True)
    errs = [np.linalg.norm(x - prob.xstar) for x in r.path]
    errs = [e for e in errs if e > 1e-13]
    ratios = [b / a for a, b in zip(errs[-6:-1], errs[-5:])]
    assert min(ratios) < 0.05
