"""Numerical regression checks for the experimental Polyak comparison."""
import unittest

import numpy as np
from scipy.optimize import linprog

from oracles.constrained_markowitz import ConstrainedMarkowitzOracle
from scripts.compare_polyak import TOL, projected_polyak
from scripts.lab3_regularization_tradeoff import constrained_reference, reference_value_bounds
from scripts.polyak_projection import feasible_projection


def portfolio(dim, seed, lam):
    params = dict(dim=dim, seed=seed, lam=lam, w_max=3 / dim)
    base = ConstrainedMarkowitzOracle(**params)
    equal = np.full(dim, 1 / dim)
    r_equal = base.ret(equal)
    return ConstrainedMarkowitzOracle(
        **params, r_min=r_equal + 0.25 * (base.max_feasible_return() - r_equal)
    )


class PolyakNumericsTest(unittest.TestCase):
    def assert_projection(self, oracle, v, level=None):
        projection = feasible_projection(v, oracle, level=level)
        self.assertLessEqual(oracle.violations(projection)["max"], 2e-12)

        normals = [oracle.b / np.linalg.norm(oracle.b)]
        thresholds = [oracle.r_min / np.linalg.norm(oracle.b)]
        if level is not None:
            normal, threshold = level
            self.assertGreaterEqual(normal @ projection - threshold, -2e-12)
            normals.append(normal / np.linalg.norm(normal))
            thresholds.append(threshold / np.linalg.norm(normal))
        gradient = projection - v
        scale = np.linalg.norm(gradient)
        lp = linprog(gradient / scale, A_eq=np.ones((1, oracle.dim)), b_eq=[1],
                     A_ub=-np.array(normals), b_ub=-np.array(thresholds),
                     bounds=[(0, oracle.w_max)] * oracle.dim)
        self.assertTrue(lp.success, lp.message)
        self.assertAlmostEqual(float(gradient @ (projection - lp.x)), 0.0, delta=2e-11)

    def test_projection_variational_inequality(self):
        for dim in (12, 50):
            oracle = portfolio(dim, seed=7, lam=1.0)
            equal = np.full(dim, 1 / dim)
            w = feasible_projection(equal, oracle)
            ref = constrained_reference(oracle)
            gradient = oracle.grad(w)
            gap = oracle.f(w) - oracle.f(ref)
            self.assert_projection(oracle, equal)
            self.assert_projection(oracle, w, (-gradient, gap - gradient @ w))

    def test_maximum_return_with_ties(self):
        oracle = ConstrainedMarkowitzOracle(dim=4, w_max=0.4, r_min=1.4)
        oracle.b = np.array([2., 1., 1., 0.])
        projection = feasible_projection(np.array([0., .1, .9, 0.]), oracle)
        np.testing.assert_allclose(projection, [.4, .2, .4, 0], atol=2e-14)
        oracle.r_min += 1e-8
        with self.assertRaisesRegex(ValueError, "Infeasible return"):
            feasible_projection(projection, oracle)

    def test_intersection_with_both_halfspaces_active(self):
        oracle = ConstrainedMarkowitzOracle(dim=4, w_max=.4, r_min=.35)
        oracle.b = np.array([1., 0., 0., 0.])
        v = np.full(4, .25)
        level = (np.array([0., 1., 0., 0.]), .35)
        projection = feasible_projection(v, oracle, level=level)
        np.testing.assert_allclose(projection, [.35, .35, .15, .15], atol=2e-14)
        self.assert_projection(oracle, v, level)

    def test_reference_accuracy_regression(self):
        oracle = portfolio(50, seed=9, lam=0.05)
        reference = constrained_reference(oracle)
        L = np.linalg.eigvalsh(oracle.A)[-1]
        pg = L * np.linalg.norm(reference - feasible_projection(
            reference - oracle.grad(reference) / L, oracle
        ))
        self.assertLessEqual(pg, TOL / 10)
        lower, upper = reference_value_bounds(oracle, reference)
        self.assertLessEqual(lower, upper)
        self.assertLess(upper - lower, 1e-12)

    def test_level_linesearch_regression(self):
        oracle = portfolio(50, seed=7, lam=1.0)
        w0 = feasible_projection(np.full(50, .02), oracle)
        f_star = oracle.f(constrained_reference(oracle))
        result = projected_polyak(oracle, w0, f_star, "level")
        self.assertTrue(result["converged"], result)
        self.assertLessEqual(result["pg_norm"], TOL)
        self.assertLessEqual(result["max_trajectory_violation"], 2e-12)
        self.assertEqual(result["gradient_evaluations"], result["iterations"] + 1)
        self.assertEqual(result["projection_calls"], 2 * result["iterations"] + 1)


if __name__ == "__main__":
    unittest.main()
