"""Benchmark every optimiser on the standard problem suite.

    python -m quasi_newton_lab.bench            # full table
    python -m quasi_newton_lab.bench --problem rosenbrock20 --gtol 1e-8
    python -m quasi_newton_lab.bench --markdown  # table for a README
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import problems as P
from .line_search_methods import bfgs, gradient_descent, lbfgs, nonlinear_cg
from .nelder_mead import nelder_mead
from .trust_region import trust_region

METHODS = {
    "steepest": lambda o, x, t: gradient_descent(o, x, gtol=t, maxiter=20000),
    "cg_PR+": lambda o, x, t: nonlinear_cg(o, x, "PR+", gtol=t),
    "cg_HZ": lambda o, x, t: nonlinear_cg(o, x, "HZ", gtol=t),
    "bfgs": lambda o, x, t: bfgs(o, x, gtol=t),
    "lbfgs_m5": lambda o, x, t: lbfgs(o, x, m=5, gtol=t),
    "newton_cg_tr": lambda o, x, t: trust_region(o, x, "exact", "steihaug", gtol=t),
    "newton_dogleg": lambda o, x, t: trust_region(o, x, "exact", "dogleg", gtol=t),
    "newton_exact_tr": lambda o, x, t: trust_region(o, x, "exact", "exact", gtol=t),
    "sr1_tr": lambda o, x, t: trust_region(o, x, "sr1", "exact", gtol=t),
    "nelder_mead": lambda o, x, t: nelder_mead(o, x, maxiter=20000),
}


def run(problem_names=None, method_names=None, gtol=1e-6):
    rows = []
    for prob in P.suite():
        if problem_names and prob.name not in problem_names:
            continue
        for name, fn in METHODS.items():
            if method_names and name not in method_names:
                continue
            obj = prob.objective()
            t0 = time.perf_counter()
            r = fn(obj, prob.x0.copy(), gtol)
            dt = time.perf_counter() - t0
            rows.append((prob.name, name, r.success, r.nit, r.nfev, r.ngev, r.nhev,
                         r.fun, r.grad_norm, dt))
    return rows


def format_rows(rows, markdown=False):
    head = ("problem", "method", "ok", "iters", "f evals", "g evals", "H evals",
            "f final", "|g|inf", "ms")
    body = [(p, m, "yes" if ok else "NO", str(it), str(fe), str(ge), str(he),
             f"{f:.3e}", "-" if np.isnan(gn) else f"{gn:.1e}", f"{1000 * t:.1f}")
            for p, m, ok, it, fe, ge, he, f, gn, t in rows]
    if markdown:
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(r) + " |" for r in body]
        return "\n".join(lines)
    w = [max(len(h), *(len(r[i]) for r in body)) for i, h in enumerate(head)]
    fmt = lambda r: "  ".join(c.ljust(w[i]) if i < 2 else c.rjust(w[i]) for i, c in enumerate(r))
    return "\n".join([fmt(head), fmt(tuple("-" * x for x in w))] + [fmt(r) for r in body])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", action="append", help="problem name (repeatable)")
    ap.add_argument("--method", action="append", choices=sorted(METHODS), help="method (repeatable)")
    ap.add_argument("--gtol", type=float, default=1e-6)
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    print(format_rows(run(a.problem, a.method, a.gtol), a.markdown))


if __name__ == "__main__":
    main()
