import sys
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src")]
from itertools import product
import numpy as np
from scipy.stats import binom
from restart_certification.core import *
from restart_certification.models import MODELS


class ProbabilityTests(unittest.TestCase):
    def test_schedules_and_overhead(self):
        self.assertEqual(fixed_cutoff(10, 0, 3).durations, (3, 3, 3, 1))
        self.assertEqual(fixed_cutoff(10, 2, 3).durations, (3, 5))
        self.assertEqual(fixed_cutoff(5, 2, 3).durations, (5,))
        for d in range(1, 30):
            for c in range(5):
                for t in range(1, d+1):
                    p = fixed_cutoff(d, c, t)
                    self.assertEqual(sum(p.durations)+(len(p.durations)-1)*c, d)

    def test_exact_enumeration(self):
        # Independent direct enumeration of all sequences of an atomic runtime.
        support, weights = (1, 3, 20), (.2, .3, .5)
        p = fixed_cutoff(7, 1, 2)
        direct = 0.
        for sequence in product(range(3), repeat=len(p.durations)):
            if any(support[v] <= t for v, t in zip(sequence, p.durations)):
                direct += np.prod([weights[v] for v in sequence])
        grid = query_grid([p])
        cdf = [sum(w for v, w in zip(support, weights) if v <= t) for t in grid]
        actual = success_probabilities(cdf, design_matrix([p], grid))[0]
        self.assertAlmostEqual(direct, actual, places=14)

    def test_probability_endpoints(self):
        matrix = np.array([[0, 1], [3, 0], [1, 1]])
        np.testing.assert_allclose(success_probabilities([0, 1], matrix), [1, 0, 1])
        np.testing.assert_allclose(success_probabilities([.2, .5], matrix), [.5, .488, .6])

    def test_memoryless_control(self):
        grid = np.arange(1, 121)
        for c in [0, 2, 8]:
            ps = policy_family(120, c, 2)
            p = success_probabilities(MODELS[0].cdf(grid), design_matrix(ps, grid))
            if c == 0:
                np.testing.assert_allclose(p, p[0], atol=1e-14)
            else:
                self.assertTrue(np.all(p <= p[0]+1e-14))

    def test_ecdf_ties_and_censoring_at_deadline(self):
        np.testing.assert_allclose(empirical_cdf([1, 2, 2, np.inf], [1, 2, 3]), [.25, .75, .75])

    def test_kl_endpoint_equations(self):
        low, high = kl_intervals(np.array([0., 1.]), 100, .05)
        a = np.log(4/.05)/100
        np.testing.assert_allclose(low, [0, np.exp(-a)], atol=1e-14)
        np.testing.assert_allclose(high, [1-np.exp(-a), 1], atol=1e-14)

    def test_kl_binomial_coverage_enumerated(self):
        # Enumerate every possible binomial sample count, no simulation.
        for n in [5, 20, 100]:
            x = np.arange(n+1)/n
            lo, hi = kl_intervals(x[:, None], n, .05)
            for p in [.001, .02, .2, .5, .95, .999]:
                outside = (p < lo[:, 0]-1e-13) | (p > hi[:, 0]+1e-13)
                self.assertLessEqual(float(binom.pmf(np.arange(n+1), n, p)[outside].sum()), .05+1e-12)

    def test_selection_guarantee_enumerated_multinomial(self):
        # Exhaust every pilot outcome for n=7 and a three-point population.
        ps = [Policy("no_restart", (4,), 0, 4), Policy("twice", (2, 2), 0, 4)]
        grid = np.array([2, 4])
        truth = np.array([.5, .51])  # F(2)=.3, F(4)=.5
        for method in ["dkw", "kl"]:
            violation = 0.
            n = 7
            for a in range(n+1):
                for b in range(n-a+1):
                    c = n-a-b
                    prob = math.factorial(n)/math.prod(math.factorial(v) for v in (a,b,c))*.3**a*.2**b*.5**c
                    res = certify(np.array([a/n, (a+b)/n]), n, ps, grid, .05, method)
                    if res["selected"] and res["gain_lower"] > truth[1]-truth[0]+1e-12:
                        violation += prob
            self.assertLessEqual(violation, .05+1e-12)

    def test_gain_fallback_and_adaptive_selection(self):
        ps = policy_family(120, 0, 2)
        grid = query_grid(ps)
        phat = next(m for m in MODELS if m.name == "deterministic").cdf(grid)
        for method in ["dkw", "kl"]:
            res = certify(phat, 1000, ps, grid, method=method)
            self.assertEqual(int(res["selected"]), 0)
            self.assertEqual(float(res["gain_lower"]), 0)

    def test_censoring_opposite_decisions(self):
        g1 = (1-.8**5)-.2
        g2 = (1-.8**5)-1
        self.assertGreater(g1, 0)
        self.assertLess(g2, 0)

    def test_search_cdf_independent_integer_path_counts(self):
        # Direct recurrence on NONABSORBED mass, unlike the model's absorbing P.
        model = MODELS[-1]
        mass = np.zeros(12)
        mass[0] = 1.
        cdf = [0.]
        for _ in range(120):
            following = np.zeros(12)
            for i, neighbors in enumerate(model.adjacency):
                if i == 2:
                    continue
                for j in neighbors:
                    if j != 2:
                        following[j] += mass[i]/len(neighbors)
            mass = following
            cdf.append(1-mass.sum())
        np.testing.assert_allclose(model.cdf(np.arange(121)), cdf, atol=2e-14)
        self.assertEqual(model.cdf([2])[0], .25)

    def test_invalid_inputs(self):
        for args in [(0, 0, 1), (10, -1, 1), (10, 0, 0), (10., 0, 1)]:
            with self.assertRaises(ValueError): fixed_cutoff(*args)
        with self.assertRaises(ValueError): Policy("bad", (5, 5), 1, 10)
        with self.assertRaises(ValueError): empirical_cdf([], [1])
        with self.assertRaises(ValueError): success_probabilities([1.1], [[1]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
