from time import perf_counter
import numpy as np
from scipy.optimize import minimize

from oracles.constrained_markowitz import ConstrainedMarkowitzOracle
from scripts.lab3_regularization_tradeoff import (
    feasible_projection,
    constrained_reference,
)


TOL = 1e-8
MAX_ITER = 20000


def projected_polyak(oracle, w0, f_star, strategy):
    L = np.linalg.eigvalsh(oracle.A)[-1]
    w = w0.copy()

    for k in range(MAX_ITER + 1):
        g = oracle.grad(w)
        gap = oracle.f(w) - f_star

        w_ref = feasible_projection(w - g / L, oracle)
        pg = L * np.linalg.norm(w - w_ref)

        if pg <= TOL or k == MAX_ITER:
            break

        if strategy == "pgd":
            w = w_ref

        elif strategy == "classic":
            eta = max(gap, 0.0) / (g @ g)
            w = feasible_projection(w - eta * g, oracle)

        elif strategy == "level":
            if gap <= 0:
                raise RuntimeError("Reference accuracy is insufficient")

            # Нормировка ограничения для SLSQP
            scale = np.linalg.norm(g)
            normal = g / scale
            level = gap / scale

            constraints = [
                {
                    "type": "eq",
                    "fun": lambda z: z.sum() - 1,
                    "jac": lambda z: np.ones_like(z),
                },
                {
                    "type": "ineq",
                    "fun": lambda z: -level - normal @ (z - w),
                    "jac": lambda z: -normal,
                },
            ]

            if oracle.r_min is not None:
                constraints.append({
                    "type": "ineq",
                    "fun": lambda z: oracle.ret(z) - oracle.r_min,
                    "jac": lambda z: oracle.b,
                })

            res = minimize(
                lambda z: 0.5 * np.sum((z - w) ** 2),
                w_ref,
                jac=lambda z: z - w,
                bounds=[(0, oracle.w_max)] * oracle.dim,
                constraints=constraints,
                method="SLSQP",
                options={"ftol": 1e-15, "maxiter": 500},
            )

            if not res.success:
                raise RuntimeError(res.message)

            if not oracle.is_feasible(res.x, tol=1e-8):
                raise RuntimeError("Infeasible projection")

            if constraints[1]["fun"](res.x) < -1e-10:
                raise RuntimeError("Level constraint violated")

            w = res.x

        else:
            raise ValueError(strategy)

    return {
        "iterations": k,
        "pg_norm": pg,
        "converged": pg <= TOL,
        "gap": oracle.f(w) - f_star,
        "violation": oracle.violations(w)["max"],
    }


def main():
    dim = 50
    params = dict(
        dim=dim,
        n_periods=300,
        seed=0,
        w_max= 3 / dim,
    )

    prototype = ConstrainedMarkowitzOracle(**params)

    base_star = constrained_reference(prototype)

    base_return = prototype.ret(base_star)
    max_return = prototype.max_feasible_return()

    r_min = base_return + 0.5 * (
            max_return - base_return
    )

    print("Base optimal return:", base_return)
    print("Maximum feasible return:", max_return)
    print("New required return:", r_min)
    oracle = ConstrainedMarkowitzOracle(
        **params, r_min=r_min
    )

    w0 = feasible_projection(
        np.full(dim, 1 / dim), oracle
    )

    w_star = constrained_reference(oracle)
    f_star = oracle.f(w_star)
    print("\n--- Reference diagnostics ---")
    print("Dimension:", dim)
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
