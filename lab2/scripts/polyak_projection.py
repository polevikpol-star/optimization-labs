"""Euclidean projections for the linear constraints of the portfolio experiment."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


PROJECTION_TOL = 2e-12


@dataclass
class ProjectionWork:
    """Count outer calls, candidate simplex projections, and scalar root solves.

    The maximum-return feasibility probe is preprocessing. Its face projection
    counts as a candidate only when it is returned at the endpoint.
    """

    projections: int = 0
    capped_simplex_calls: int = 0
    auxiliary_solves: int = 0


def capped_simplex_projection(v, cap, budget=1.0):
    """Solve sum(clip(v - theta, 0, cap)) = budget between its breakpoints."""
    v = np.asarray(v, dtype=float)
    if not 0 <= budget <= len(v) * cap:
        raise ValueError("Empty capped simplex")
    if budget == 0:
        return np.zeros_like(v)
    if budget == len(v) * cap:
        return np.full_like(v, cap)

    v = v - np.max(v)
    breaks = np.concatenate((v - cap, v))
    order = np.argsort(breaks)
    breaks = breaks[order]
    slopes = np.cumsum(np.where(order < len(v), -1, 1))
    totals = len(v) * cap + np.r_[0, np.cumsum(slopes[:-1] * np.diff(breaks))]
    right = min(np.searchsorted(-totals, -budget), len(breaks) - 1)
    left = right - 1
    theta = breaks[right]
    if slopes[left]:
        theta = breaks[left] + (budget - totals[left]) / slopes[left]

    shifted = v - theta
    weights = np.clip(shifted, 0, cap)
    free = np.count_nonzero((shifted > 0) & (shifted < cap))
    if free:
        weights = np.clip(shifted - (weights.sum() - budget) / free, 0, cap)
    return weights


def _halfspace_projection(v, normal, threshold, project, work):
    """Project onto C intersect {z: normal @ z >= threshold} using its dual."""
    z = project(v)
    deficit = threshold - normal @ z
    if deficit <= 8 * np.finfo(float).eps:
        return z

    def residual(multiplier):
        return normal @ project(v + multiplier * normal) - threshold

    hi = deficit
    for _ in range(64):
        if residual(hi) >= 0:
            work.auxiliary_solves += 1
            multiplier = brentq(residual, 0, hi, xtol=5e-15)
            return project(v + multiplier * normal)
        hi *= 2
    raise RuntimeError("Could not bracket the halfspace projection multiplier")


def _on_maximum_return_face(v, b, cap):
    """Project onto the maximum-return face, including tied marginal assets."""
    cutoff = np.sort(b)[::-1][min(int(np.ceil(1 / cap)) - 1, len(b) - 1)]
    above = b > cutoff
    tied = b == cutoff
    z = np.where(above, cap, 0.0)
    budget = np.clip(1 - cap * np.count_nonzero(above), 0, cap * np.count_nonzero(tied))
    z[tied] = capped_simplex_projection(v[tied], cap, budget)
    return z


def feasible_projection(v, oracle, *, level=None, work=None):
    """Project onto the portfolio polytope, optionally intersected with a halfspace.

    The optional level is (normal, threshold) for normal @ z >= threshold.
    """
    if oracle.risk_max is not None:
        raise ValueError("Projection with a quadratic risk constraint is unsupported")
    if work is None:
        work = ProjectionWork()
    work.projections += 1
    cap = oracle.w_max
    v = np.asarray(v, dtype=float)
    if cap * len(v) < 1:
        raise ValueError("Empty capped simplex")

    def simplex(point):
        work.capped_simplex_calls += 1
        return capped_simplex_projection(point, cap)

    def portfolio(point):
        if oracle.r_min is None:
            return simplex(point)

        centered = oracle.b - oracle.b.mean()
        scale = np.linalg.norm(centered)
        threshold = oracle.r_min - oracle.b.mean()
        if scale == 0:
            if threshold > 0:
                raise ValueError("Infeasible return constraint")
            return simplex(point)

        # At maximum return, a finite multiplier can be numerically indeterminate.
        normal = centered / scale
        threshold /= scale
        max_weights = _on_maximum_return_face(point, oracle.b, cap)
        max_slack = normal @ max_weights - threshold
        if max_slack < -8 * np.finfo(float).eps:
            raise ValueError("Infeasible return constraint")
        if max_slack <= 8 * np.finfo(float).eps:
            work.capped_simplex_calls += 1
            return max_weights
        return _halfspace_projection(point, normal, threshold, simplex, work)

    if level is None:
        z = portfolio(v)
    else:
        normal, threshold = level
        threshold -= normal.mean()
        normal = normal - normal.mean()
        scale = np.linalg.norm(normal)
        if scale == 0:
            if threshold > 0:
                raise ValueError("Infeasible level constraint")
            z = portfolio(v)
        else:
            normal, threshold = normal / scale, threshold / scale
            z = _halfspace_projection(v, normal, threshold, portfolio, work)
            if threshold - normal @ z > PROJECTION_TOL:
                raise RuntimeError("Level constraint violated")

    if not np.all(np.isfinite(z)) or not oracle.is_feasible(z, tol=PROJECTION_TOL):
        raise RuntimeError(f"Projection infeasible: {oracle.violations(z)}")
    return z
