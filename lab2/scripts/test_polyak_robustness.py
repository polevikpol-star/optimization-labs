"""Run the Polyak comparison over the planned grid and retain every outcome."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from oracles.constrained_markowitz import ConstrainedMarkowitzOracle
from scripts.compare_polyak import MAX_ITER, TOL, projected_polyak
from scripts.lab3_regularization_tradeoff import (
    constrained_reference,
    feasible_projection,
    reference_value_bounds,
)


STRATEGIES = ("pgd", "classic", "level")
CLASSIC_SEEDS = (0, 7)
FIELDS = (
    "dim", "seed", "lam", "strict", "strategy", "condition_number", "r_min",
    "return_slack", "reference_pg", "reference_violation", "f_star",
    "reference_lower", "reference_value_width", "iterations", "time_seconds",
    "gradient_evaluations", "projection_calls", "capped_simplex_calls",
    "auxiliary_optimizer_calls", "pg_norm", "gap", "violation",
    "max_trajectory_violation", "converged", "status", "error", "skip_reason",
)


def experiment(dim, seed, lam, strict, classic_seeds):
    params = dict(dim=dim, n_periods=300, seed=seed, w_max=3 / dim, lam=lam)
    prototype = ConstrainedMarkowitzOracle(**params)
    equal = np.full(dim, 1 / dim)
    max_return = prototype.max_feasible_return()
    info = dict(dim=dim, seed=seed, lam=lam, strict=strict,
                condition_number=float(np.linalg.cond(prototype.A)))
    rows = [dict(info, strategy=strategy, converged=False) for strategy in STRATEGIES]
    skip_reason = ""
    setup_error = ""
    try:
        if max_return is None:
            raise RuntimeError("Maximum-return LP failed")
        if strict:
            base_return = prototype.ret(constrained_reference(prototype))
            if max_return - base_return <= 1e-10:
                skip_reason = "no room for stricter return"
            r_min = base_return + 0.5 * (max_return - base_return)
        else:
            equal_return = prototype.ret(equal)
            r_min = equal_return + 0.25 * (max_return - equal_return)

        if not skip_reason:
            info["r_min"] = r_min
            oracle = ConstrainedMarkowitzOracle(**params, r_min=r_min)
            w0 = feasible_projection(equal, oracle)
            w_star = constrained_reference(oracle)
            f_star = float(oracle.f(w_star))
            L = np.linalg.eigvalsh(oracle.A)[-1]
            ref_pg = L * np.linalg.norm(
                w_star - feasible_projection(w_star - oracle.grad(w_star) / L, oracle)
            )
            info.update(f_star=f_star, reference_pg=float(ref_pg),
                        return_slack=oracle.ret(w_star) - r_min,
                        reference_violation=float(oracle.violations(w_star)["max"]))
            lower, upper = reference_value_bounds(oracle, w_star)
            info.update(reference_lower=lower, reference_value_width=upper - lower)
            if ref_pg > TOL / 10:
                raise RuntimeError("Reference accuracy is insufficient")
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        setup_error = str(exc)

    for row in rows:
        row.update(info)
        strategy = row["strategy"]
        if skip_reason:
            row.update(status="skipped_case", skip_reason=skip_reason)
        elif strategy == "classic" and seed not in classic_seeds:
            row.update(status="not_selected", skip_reason="outside Classic seed subset")
        elif setup_error:
            row.update(status="setup_error", error=setup_error)
        else:
            start = perf_counter()
            row.update(projected_polyak(oracle, w0, f_star, strategy))
            row["time_seconds"] = perf_counter() - start
        print(row, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-classic", action="store_true",
                        help="include all seeds for Classic Polyak")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/polyak_robustness.csv")
    args = parser.parse_args()
    classic_seeds = range(10) if args.full_classic else CLASSIC_SEEDS
    cases = product((12, 50), range(10), (1.0, 0.05), (False, True))
    rows = [row for case in cases for row in experiment(*case, classic_seeds)]

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out)

    assert len(rows) == 80 * len(STRATEGIES)
    print(f"\n--- SUMMARY (TOL={TOL:g}, MAX_ITER={MAX_ITER}) ---")
    for seeds in (range(10), classic_seeds) if not args.full_classic else (range(10),):
        print(f"Seeds: {list(seeds)}")
        for strategy in STRATEGIES:
            if strategy == "classic" and seeds != classic_seeds:
                continue
            group = [r for r in rows if r["strategy"] == strategy and r["seed"] in seeds]
            successful = [r for r in group if r["converged"]]
            statuses = {status: sum(r["status"] == status for r in group)
                        for status in sorted({r["status"] for r in group})}
            print(strategy, statuses)
            if successful:
                print("Median successful iterations:", median(r["iterations"] for r in successful))
                print("Median successful time (s):", median(r["time_seconds"] for r in successful))
    print("Saved:", out)


if __name__ == "__main__":
    main()
