# quasi_newton_lab

Unconstrained smooth optimisation written from first principles in NumPy: the line searches, nonlinear conjugate gradients, BFGS, L‑BFGS, SR1 and Newton trust region methods that sit underneath `scipy.optimize.minimize`, PyTorch's `LBFGS` and most of classical machine learning, rebuilt so every piece can be read, tested and compared.

No SciPy. The only dependency is NumPy.

## Why this exists

Most people meet these algorithms as a `method="L-BFGS-B"` string. That hides the parts that actually decide whether an optimiser works: how the step length is chosen, why BFGS needs the curvature condition, why SR1 is paired with trust regions instead of line searches, and what happens when the Hessian is indefinite or singular. This project implements each of those pieces as a small, separately tested function, then assembles them into complete optimisers with exact evaluation counts, so you can see which method wins on which kind of problem and why.

## What is inside

| Module | Contents |
|---|---|
| `line_search.py` | Strong Wolfe bracketing and zoom (Nocedal and Wright, Alg. 3.5 and 3.6) with safeguarded cubic interpolation; Armijo backtracking with quadratic then cubic interpolation; a Hager and Zhang style **approximate Wolfe** fallback for when round‑off swamps the Armijo test |
| `line_search_methods.py` | Steepest descent; nonlinear CG with **FR, PR+, HS, DY and HZ** updates plus periodic and Powell restarts; **BFGS** with Shanno and Phua initial scaling and safe update skipping; **L‑BFGS** two loop recursion with bounded memory |
| `trust_subproblem.py` | Cauchy point, dogleg, **Steihaug and Toint truncated CG**, and an **exact More and Sorensen style solver** via eigendecomposition and the secular equation, including the hard case |
| `trust_region.py` | One trust region driver, any combination of model Hessian (`exact`, `sr1`, `bfgs`) and subproblem solver (`cauchy`, `dogleg`, `steihaug`, `exact`). Newton‑CG, dogleg Newton and SR1 trust region are just presets |
| `nelder_mead.py` | Derivative free simplex search with Gao and Han adaptive coefficients, the baseline every gradient method should beat |
| `problems.py` | Rosenbrock (chained, any n), Beale, Himmelblau, Powell singular, Wood, conditioned quadratics and L2 regularised logistic regression, all with analytic gradients and Hessians |
| `checks.py` | Central difference gradient and Hessian checkers |
| `bench.py` | Benchmark CLI that runs every method on every problem and prints iteration and evaluation counts |

## Quick start

```bash
git clone https://github.com/MohammadHossinzehi/quasi_newton_lab.git
cd quasi_newton_lab
pip install numpy pytest

python -m pytest -q                 # 231 tests, about a second
python -m quasi_newton_lab          # full benchmark table
python -m quasi_newton_lab.bench --problem wood --method bfgs --method newton_dogleg
python -m quasi_newton_lab.bench --markdown   # table formatted for a README
```

Using it from Python:

```python
import numpy as np
from quasi_newton_lab import Objective, bfgs, lbfgs, newton_cg, trust_region, problems

prob = problems.rosenbrock(20)
res = lbfgs(prob.objective(), prob.x0, m=5)
print(res)   # success, f, |g|, iterations, f/g/H evaluation counts

# your own function: gradient optional (central differences are used and counted)
obj = Objective(lambda x: np.sum((x - 3) ** 4) + x @ x,
                grad=lambda x: 4 * (x - 3) ** 3 + 2 * x)
print(bfgs(obj, np.zeros(5)).x)

# mix and match a trust region method
res = trust_region(prob.objective(), prob.x0, hessian="sr1", subproblem="exact")
```

Every optimiser returns an `OptimizeResult` with `x`, `fun`, `grad_norm`, `nit`, `nfev`, `ngev`, `nhev`, `success`, `message`, the objective `history`, optionally the iterate `path`, and method specific `extra` data (the final inverse Hessian for BFGS, restart counts for CG, accepted and rejected steps for trust regions).

## Benchmark

Gradient tolerance 1e‑6 (infinity norm), standard starting points. Excerpt from `python -m quasi_newton_lab.bench`:

| problem | method | ok | iters | f evals | g evals | H evals |
|---|---|---|---|---|---|---|
| rosenbrock20 | steepest | yes | 17681 | 17970 | 17970 | 0 |
| rosenbrock20 | cg_HZ | yes | 218 | 491 | 491 | 0 |
| rosenbrock20 | bfgs | yes | 145 | 159 | 159 | 0 |
| rosenbrock20 | lbfgs_m5 | yes | 152 | 172 | 172 | 0 |
| rosenbrock20 | newton_cg_tr | yes | 138 | 139 | 139 | 128 |
| rosenbrock20 | sr1_tr | yes | 184 | 185 | 185 | 0 |
| rosenbrock20 | nelder_mead | NO | 20000 | 24843 | 0 | 0 |
| powell_singular | steepest | NO | 20000 | 20312 | 20312 | 0 |
| powell_singular | bfgs | yes | 58 | 59 | 59 | 0 |
| powell_singular | newton_exact_tr | yes | 17 | 18 | 18 | 18 |
| wood | bfgs | yes | 34 | 45 | 45 | 0 |
| wood | newton_dogleg | yes | 2863 | 2864 | 2864 | 2859 |
| wood | newton_exact_tr | yes | 45 | 46 | 46 | 40 |
| logistic400x20 | cg_PR+ | yes | 52 | 107 | 107 | 0 |
| logistic400x20 | lbfgs_m5 | yes | 59 | 63 | 63 | 0 |
| logistic400x20 | newton_cg_tr | yes | 8 | 9 | 9 | 9 |

Things worth noticing:

* **Quasi‑Newton methods take about one function evaluation per iteration.** With the Shanno and Phua scaled start, the unit step is accepted almost every time, so the line search is nearly free. Nonlinear CG needs two to three evaluations per iteration because it relies on a tighter curvature condition.
* **Dogleg Newton crawls on Wood (2863 iterations).** Wood's Hessian is indefinite along much of the path. Dogleg needs a positive definite model, so it falls back to the Cauchy point, which is just steepest descent with a trust region. The exact subproblem solver uses the negative curvature and finishes in 45. This is the textbook argument for Steihaug CG and More and Sorensen, reproduced in numbers.
* **Steepest descent fails on Powell singular.** The Hessian at the solution is singular, so convergence is sublinear and 20000 iterations are not enough; every curvature aware method copes.
* **Newton finds a different minimum on chained Rosenbrock 20.** For n ≥ 4 that function has a second local minimiser near x₁ = −1 with f ≈ 3.987. Pure Newton from the standard start lands there; the quasi‑Newton methods reach the global one. The test suite checks this explicitly so it is documented as a property of the function, not mistaken for a bug.

## Design decisions

**One driver per family.** All line search methods share a single loop and differ only in a small direction object (`next`, `update`, `restart`). All trust region methods share one driver and differ only in the Hessian model and subproblem solver. That keeps the comparisons fair: same stopping rule, same line search, same counting.

**Updates are pure functions.** `bfgs_update`, `sr1_update` and `lbfgs_direction` take matrices and vectors and return matrices and vectors, so their algebraic properties are tested directly instead of only through end to end runs.

**Evaluation counting lives in the objective.** Iteration counts are misleading across families: a trust region iteration and a line search iteration do very different amounts of work. `Objective` counts every f, gradient and Hessian call, including the central difference fallback (2n function calls per gradient).

**Approximate Wolfe fallback.** Near a minimiser of a badly conditioned problem, f(x + αp) and f(x) agree to almost all their digits and round‑off decides the Armijo test. The textbook search then fails even though the gradient, which is computed accurately, clearly shows where the minimum along the line is. Following Hager and Zhang (2005), the search switches to derivative based bracketing when f differences fall inside a noise band and accepts steps that satisfy the curvature conditions with f within that band. Without it, CG stalls at |g| ≈ 2e‑6 on the 30 dimensional quadratic with condition number 1000; with it, it converges. Pass `approx_eps=0` for the textbook behaviour.

**Robustness details that matter in practice.** The strong Wolfe search survives `inf` values (it treats them as a failed decrease and bisects), the initial step guess for steepest descent and CG rejects round‑off driven negative estimates, BFGS and L‑BFGS skip updates with s'y ≤ 0 instead of losing positive definiteness, SR1 skips updates with a vanishing denominator, and the logistic loss uses `logaddexp` and `tanh` so huge margins cannot overflow.

## Testing

231 tests, run with `python -m pytest -q`. Most of them check mathematical properties against an independent oracle rather than comparing against stored numbers:

* **Derivatives:** every problem's gradient and Hessian against central differences at random points; Hessians exactly symmetric; known minimisers stationary; Powell's Hessian singular at the solution.
* **Line search:** the strong Wolfe conditions are asserted on the returned step for 5 problems × 3 values of c2 × 3 initial steps × random directions; cubic interpolation finds the exact step on a quadratic in at most 3 evaluations; ascent directions are rejected; `inf` values are survived; the search still returns a valid curvature step when f differences are down at round‑off level.
* **Quasi‑Newton theory:** the BFGS update satisfies the secant equation and stays symmetric positive definite over 50 random updates; SR1 recovers an indefinite quadratic's Hessian exactly after n independent steps (hereditary property); the two loop recursion equals the dense BFGS matrix product; BFGS with exact line searches terminates on a quadratic in n steps with H = A⁻¹; all five CG variants reproduce linear CG, reaching the minimiser at iteration n and not before; L‑BFGS with unlimited memory reproduces the BFGS iterates; BFGS shows superlinear and Newton quadratic local convergence.
* **Trust region subproblem:** the exact solver is checked against a brute force polar grid oracle on 25 random, often indefinite 2D models, against the More and Sorensen optimality conditions in 6D, and on the hard case; dogleg and Steihaug always land between the Cauchy point and the exact solution in model value; Steihaug stops on negative curvature at the boundary.
* **End to end:** 10 method configurations × 7 problems converge to the known minimum with monotone objective histories; Newton escapes Himmelblau's local maximum; evaluation counters match independently counted calls exactly.

## References

* J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006 (chapters 3, 4, 5, 6 and 7).
* W. W. Hager and H. Zhang, A new conjugate gradient method with guaranteed descent and an efficient line search, *SIAM J. Optim.* 16(1), 2005.
* J. J. Moré and D. C. Sorensen, Computing a trust region step, *SIAM J. Sci. Stat. Comput.* 4(3), 1983.
* T. Steihaug, The conjugate gradient method and trust regions in large scale optimization, *SIAM J. Numer. Anal.* 20(3), 1983.
* F. Gao and L. Han, Implementing the Nelder and Mead simplex algorithm with adaptive parameters, *Comput. Optim. Appl.* 51, 2012.
* J. J. Moré, B. S. Garbow and K. E. Hillstrom, Testing unconstrained optimization software, *ACM TOMS* 7(1), 1981 (test problems).

## License

MIT
