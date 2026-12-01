from time import perf_counter
import numpy as np

from oracles.constrained_markowitz import ConstrainedMarkowitzOracle
from scripts.polyak_projection import ProjectionWork
from scripts.lab3_regularization_tradeoff import (
    feasible_projection,
    constrained_reference,
)


TOL = 1e-8
MAX_ITER = 20000


def projected_polyak(oracle, w0, f_star, strategy, *, observe=None):
    if strategy not in ("pgd", "classic", "level"):
        raise ValueError(strategy)

    started = perf_counter() if observe is not None else None
    L = np.linalg.eigvalsh(oracle.A)[-1]
    w = w0.copy()
    work = ProjectionWork()
    gradient_evaluations = 0
    max_violation = oracle.violations(w)["max"]
    pg = None
    gap = oracle.f(w) - f_star
    status = "iteration_limit"
    error = ""

    for k in range(MAX_ITER + 1):
        try:
            gradient_evaluations += 1
            g = oracle.grad(w)
            w_ref = feasible_projection(w - g / L, oracle, work=work)
            pg = float(L * np.linalg.norm(w - w_ref))
            if observe is not None:
                observe(k, perf_counter() - started, pg, float(gap))
            if pg <= TOL:
                status = "converged"
                break
            if k == MAX_ITER:
                break

            if strategy == "pgd":
                next_w = w_ref
            elif strategy == "classic":
                eta = max(gap, 0.0) / (g @ g)
                next_w = feasible_projection(w - eta * g, oracle, work=work)
            else:
                level = (-g, gap - g @ w)
                next_w = feasible_projection(w, oracle, level=level, work=work)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            status = "method_error"
            error = str(exc)
            break

        w = next_w
        gap = oracle.f(w) - f_star
        max_violation = max(max_violation, oracle.violations(w)["max"])
        pg = None

    return {
        "iterations": k,
        "gradient_evaluations": gradient_evaluations,
        "projection_calls": work.projections,
        "capped_simplex_calls": work.capped_simplex_calls,
        "auxiliary_optimizer_calls": work.auxiliary_solves,
        "pg_norm": pg,
        "converged": status == "converged",
        "gap": float(gap),
        "violation": float(oracle.violations(w)["max"]),
        "max_trajectory_violation": float(max_violation),
        "status": status,
        "error": error,
    }


def active_return_case():
    dim = 50
    params = dict(dim=dim, n_periods=300, seed=0, w_max=3 / dim)
    prototype = ConstrainedMarkowitzOracle(**params)
    base_return = prototype.ret(constrained_reference(prototype))
    max_return = prototype.max_feasible_return()
    r_min = base_return + 0.5 * (max_return - base_return)
    oracle = ConstrainedMarkowitzOracle(**params, r_min=r_min)
    w0 = feasible_projection(np.full(dim, 1 / dim), oracle)
    w_star = constrained_reference(oracle)
    return oracle, w0, w_star, base_return, max_return


def main():
    oracle, w0, w_star, base_return, max_return = active_return_case()
    f_star = oracle.f(w_star)
    print("Base optimal return:", base_return)
    print("Maximum feasible return:", max_return)
    print("New required return:", oracle.r_min)
    print("\n--- Reference diagnostics ---")
    print("Dimension:", oracle.dim)
    print("Condition number:", np.linalg.cond(oracle.A))
    print("Gradient norm:", np.linalg.norm(oracle.grad(w_star)))
    print("Required return:", oracle.r_min)
    print("Actual return:", oracle.ret(w_star))
    print("Return slack:", oracle.ret(w_star) - oracle.r_min)
    print("Zero weights:", np.sum(w_star <= 1e-8))
    print("Upper-bound weights:",
          np.sum(w_star >= oracle.w_max - 1e-8))
    print("Interior weights:",
          np.sum((w_star > 1e-8) &
                 (w_star < oracle.w_max - 1e-8)))

    L = np.linalg.eigvalsh(oracle.A)[-1]

    ref_pg = L * np.linalg.norm(
        w_star - feasible_projection(
            w_star - oracle.grad(w_star) / L,
            oracle,
        )
    )

    print("Reference f_star:", f_star)
    print("Reference PG norm:", ref_pg)

    for strategy in ("pgd", "classic", "level"):
        start = perf_counter()

        result = projected_polyak(
            oracle, w0, f_star, strategy
        )

        result["time_seconds"] = perf_counter() - start

        print(strategy, result, flush=True)


if __name__ == "__main__":
    main()
