"""quasi_newton_lab: unconstrained optimisation from first principles in NumPy."""
from .objective import Objective, OptimizeResult
from .line_search import strong_wolfe, backtracking, LineSearchError
from .line_search_methods import (gradient_descent, nonlinear_cg, bfgs, lbfgs,
                                  bfgs_update, sr1_update, lbfgs_direction)
from .trust_region import trust_region, newton_cg, sr1_trust_region
from .nelder_mead import nelder_mead
from .checks import check_gradient, check_hessian
from . import problems, trust_subproblem

__all__ = [
    "Objective", "OptimizeResult", "strong_wolfe", "backtracking", "LineSearchError",
    "gradient_descent", "nonlinear_cg", "bfgs", "lbfgs", "bfgs_update", "sr1_update",
    "lbfgs_direction", "trust_region", "newton_cg", "sr1_trust_region", "nelder_mead",
    "check_gradient", "check_hessian", "problems", "trust_subproblem",
]
__version__ = "1.0.0"
