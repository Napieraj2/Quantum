"""Checks for Ian Chuang's independent fixed-count BB84 calculation."""

import unittest

import numpy as np

from bb84_power_check import (BASELINE, COUNTS, bit_error_probs, calculate,
                              count_grid, cutoff_exact, joint_probability,
                              normal_power, statistics_from_counts)


class BB84ControlTests(unittest.TestCase):
    def test_no_attack_rates(self):
        np.testing.assert_allclose(bit_error_probs(0.0, 0.5), BASELINE)

    def test_uniform_eve_and_biased_eve(self):
        uniform = bit_error_probs(0.2, 0.5, np.zeros(4))
        np.testing.assert_allclose(uniform, np.full(4, 0.05))
        biased = bit_error_probs(0.2, 0.9, np.zeros(4))
        np.testing.assert_allclose(biased, [0.01, 0.01, 0.09, 0.09])

    def test_joint_mass_sums_to_one(self):
        grid = count_grid(COUNTS)
        self.assertAlmostEqual(float(joint_probability(grid, COUNTS, BASELINE).sum()), 1.0, 10)

    def test_exact_null_size_and_basis_equivalence(self):
        grid = count_grid(COUNTS)
        null_mass = joint_probability(grid, COUNTS, BASELINE)
        stats = statistics_from_counts(grid, COUNTS, BASELINE)
        for name in stats:
            cut = cutoff_exact(stats[name], null_mass)
            self.assertLessEqual(float(null_mass[stats[name] > cut].sum()), 0.05 + 1e-11)
        # The implementation reuses U2 under the U4 label because equal
        # within-basis baselines make the two proposal formulas identical.
        self.assertIs(stats["U2"], stats["U4"])
        weights4 = (1 - 2 * BASELINE) / (BASELINE * (1 - BASELINE))
        direct_u4 = (grid - COUNTS * BASELINE) @ weights4
        np.testing.assert_allclose(stats["U2"], direct_u4, atol=5.1e-10, rtol=0)

    def test_basis_score_rejects_unequal_within_basis_rates(self):
        q = np.array([0.002, 0.003, 0.038, 0.038])
        with self.assertRaises(ValueError):
            statistics_from_counts(np.zeros((1, 4), dtype=int), COUNTS, q)
        almost_equal = BASELINE.copy()
        almost_equal[1] = np.nextafter(almost_equal[0], 1.0)
        with self.assertRaises(ValueError):
            statistics_from_counts(
                np.zeros((1, 4), dtype=int), COUNTS, almost_equal
            )

    def test_normal_u4_retains_state_specific_weights(self):
        n = np.array([10, 20, 30, 40])
        q = np.array([0.01, 0.03, 0.07, 0.20])
        p = np.array([0.02, 0.08, 0.11, 0.27])
        u2 = normal_power("U2", 3.7, n, q, p)
        u4 = normal_power("U4", 3.7, n, q, p)
        self.assertNotAlmostEqual(u2, u4, places=6)

    def test_exact_power_and_monte_carlo_agree(self):
        rows = calculate(trials=15000, seed=123)
        for row in rows:
            self.assertLess(abs(row["power_exact"] - row["power_monte_carlo"]), 0.025)
            self.assertLessEqual(row["null_alpha_exact"], 0.05 + 1e-10)
        for row in rows:
            if row["test"] == "U4":
                companion = next(x for x in rows if x["test"] == "U2" and
                                 x["f"] == row["f"] and x["r_Z"] == row["r_Z"])
                for key in (
                    "null_alpha_exact", "cutoff_strict_gt", "power_exact",
                    "power_monte_carlo", "mc_se", "power_normal_approx",
                ):
                    self.assertEqual(row[key], companion[key])


if __name__ == "__main__":
    unittest.main()
