"""Small checks for the BB84 validation code."""

from dataclasses import replace
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from validation.independent_bb84_validation import (
    ALPHA,
    BASELINE,
    COUNTS,
    SEED,
    bit_error_probs,
    calculate,
    count_grid,
    cutoff_exact,
    joint_probability,
    measurement_probabilities,
    normal_power,
    simulate_rounds,
    statistics_from_counts,
)
from quantum_study.bb84 import (
    bb84_config,
    plot_alarm_curves,
    run_terminal,
    summarize_calibration,
)


class BB84ValidationTests(unittest.TestCase):
    def test_broad_preset_has_distinct_rate_pairs(self):
        profiles = bb84_config("broad").noise_profiles
        pairs = [profile[1:] for profile in profiles]
        self.assertEqual(len(profiles), 10)
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertIn(("Erven reference", 0.002, 0.038), profiles)

    def test_noiseless_final_rule_uses_cutoff_tie_probability(self):
        config = replace(
            bb84_config("quick"), noise_profiles=(("No noise", 0.0, 0.0),),
            check_budgets=(20,), calibration_sizes=(), intercept_fractions=(0.025,),
            cutoff_trials=40, evaluation_trials=40, target_false_alarm=0.075,
        )
        results = run_terminal(config)
        null = results[~results["is_attack"]]
        np.testing.assert_array_equal(null["cutoff"], np.zeros(3))
        np.testing.assert_array_equal(null["normal_approximation"], [config.target_false_alarm] * 3)

        attacked_weighted = results[results["is_attack"] & results["detector"].ne("Pooled QBER")]
        np.testing.assert_array_equal(attacked_weighted["normal_approximation"], [np.nan, np.nan])

    def test_result_target_and_legacy_erven_name_are_plot_safe(self):
        config = replace(
            bb84_config("quick"),
            check_budgets=(20,), intercept_fractions=(0.025,),
            calibration_sizes=(10,), baseline_fits=1,
            cutoff_trials=40, evaluation_trials=40,
            target_false_alarm=0.075,
        )
        results = run_terminal(config)
        self.assertEqual(set(results["target_false_alarm"]), {0.075})
        self.assertIn("target_false_alarm", summarize_calibration(results))

        def plot(frame=results, active_config=config, profile="Erven reference", **kwargs):
            return plot_alarm_curves(
                frame, active_config, profile=profile,
                calibration_size=10, fit=1, eve_p_z=0.5, **kwargs,
            )

        figure, table = plot(profile="2% mean, higher X", power_reference=None)
        self.addCleanup(plt.close, figure)
        self.assertEqual(table.attrs.get("noise_profile"), "Erven reference")
        self.assertIn("7.5% null target", figure.axes[0].get_legend_handles_labels()[1])
        with self.assertRaisesRegex(ValueError, "different false-alarm targets"):
            plot(active_config=replace(config, target_false_alarm=0.05))
        selected_index = results.index[
            results["calibration_trials_per_state"].eq(10)
        ][0]
        incomplete = results.copy()
        incomplete.loc[selected_index, "target_false_alarm"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing false-alarm targets"):
            plot(incomplete)
        mixed = results.copy()
        mixed.loc[selected_index, "target_false_alarm"] = 0.20
        with self.assertRaisesRegex(ValueError, "mixed false-alarm targets"):
            plot(mixed)

    def test_measurement_probabilities(self):
        table = measurement_probabilities()
        self.assertEqual(table.shape, (4, 2, 2))
        np.testing.assert_allclose(table.sum(axis=2), 1.0)
        np.testing.assert_allclose(table[0, 0], (1.0, 0.0))
        np.testing.assert_allclose(table[3, 1], (0.0, 1.0))
        np.testing.assert_allclose(table[2, 0], (0.5, 0.5))

    def test_no_eve_and_no_baseline_errors(self):
        result = simulate_rounds(50_000, 0.0, (0, 0, 0, 0), seed=42)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["qber"], 0.0)

    def test_full_intercept(self):
        result = simulate_rounds(200_000, 1.0, (0, 0, 0, 0), seed=42)
        self.assertAlmostEqual(result["qber"], 0.25, delta=0.006)

    def test_unequal_baselines(self):
        f = 0.2
        q0 = np.array((0.01, 0.03, 0.05, 0.11))
        result = simulate_rounds(400_000, f, q0, seed=SEED + 100)
        attack = f / 4
        predicted = q0 + attack - 2 * q0 * attack
        measured = result["state_errors"] / result["state_counts"]
        standard_error = np.sqrt(predicted * (1 - predicted) / result["state_counts"])
        self.assertTrue(np.all(np.abs(measured - predicted) < 6 * standard_error))

    def test_same_seed_same_counts(self):
        first = simulate_rounds(20_000, 0.4, (0, 0, 0, 0), seed=17)
        second = simulate_rounds(20_000, 0.4, (0, 0, 0, 0), seed=17)
        self.assertEqual(first["sifted"], second["sifted"])
        self.assertEqual(first["errors"], second["errors"])

    def test_runs_without_file_variable(self):
        # Check the editor-style case where the runner does not set __file__.
        script = Path(__file__).with_name("independent_bb84_validation.py")
        namespace = {"__name__": "bb84_check"}
        exec(compile(script.read_text(encoding="utf-8"), "<exec>", "exec"), namespace)
        self.assertEqual(namespace["OUTPUT_DIR"].name, "results")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate_rounds(10, 1.5, (0, 0, 0, 0), seed=1)
        with self.assertRaises(ValueError):
            simulate_rounds(10, 0.2, (0.01, 0.03), seed=1)
        with self.assertRaises(ValueError):
            simulate_rounds(10, 0.2, (np.nan, 0, 0, 0), seed=1)


class BB84PowerTests(unittest.TestCase):
    def test_no_attack_rates(self):
        np.testing.assert_allclose(bit_error_probs(0.0, 0.5), BASELINE)

    def test_uniform_eve_and_biased_eve(self):
        np.testing.assert_allclose(
            bit_error_probs(0.2, 0.5, np.zeros(4)), np.full(4, 0.05),
        )
        np.testing.assert_allclose(
            bit_error_probs(0.2, 0.9, np.zeros(4)),
            [0.01, 0.01, 0.09, 0.09],
        )

    def test_joint_mass_sums_to_one(self):
        grid = count_grid(COUNTS)
        self.assertAlmostEqual(
            float(joint_probability(grid, COUNTS, BASELINE).sum()), 1.0, 10,
        )

    def test_exact_null_size_and_basis_equivalence(self):
        grid = count_grid(COUNTS)
        null_mass = joint_probability(grid, COUNTS, BASELINE)
        statistics = statistics_from_counts(grid, COUNTS, BASELINE)
        for values in statistics.values():
            cutoff = cutoff_exact(values, null_mass)
            self.assertLessEqual(
                float(null_mass[values > cutoff].sum()), ALPHA + 1e-11,
            )
        self.assertIs(statistics["U2"], statistics["U4"])
        weights = (1 - 2 * BASELINE) / (BASELINE * (1 - BASELINE))
        direct_u4 = (grid - COUNTS * BASELINE) @ weights
        np.testing.assert_allclose(
            statistics["U2"], direct_u4, atol=5.1e-10, rtol=0,
        )

    def test_basis_score_rejects_unequal_within_basis_rates(self):
        for q in (
            np.array([0.002, 0.003, 0.038, 0.038]),
            np.array([np.nextafter(0.002, 1.0), 0.002, 0.038, 0.038]),
        ):
            with self.assertRaises(ValueError):
                statistics_from_counts(np.zeros((1, 4), dtype=int), COUNTS, q)

    def test_normal_power_centers_each_detector_at_its_baseline(self):
        n = np.array([10, 20, 30, 40])
        q = np.array([0.01, 0.03, 0.07, 0.20])
        p = np.array([0.02, 0.08, 0.11, 0.27])
        # Direct calculations of the grouped-basis and per-state moments give
        # different centers when the two states have unequal rates and counts.
        self.assertAlmostEqual(normal_power("U2", 3.7, n, q, p), 0.897067568583, places=10)
        self.assertAlmostEqual(normal_power("U4", 3.7, n, q, p), 0.845025834479, places=10)

    def test_exact_power_and_monte_carlo_agree(self):
        trials = 15_000
        rows = calculate(trials=trials, seed=123)
        self.assertEqual({row["test"] for row in rows}, {"pooled", "U2", "U4"})
        for row in rows:
            exact = row["power_exact"]
            sampling_error = np.sqrt(exact * (1 - exact) / trials)
            self.assertLessEqual(abs(exact - row["power_monte_carlo"]), 5 * sampling_error + 1 / trials)
            self.assertLessEqual(row["null_alpha_exact"], ALPHA + 1e-10)

    def test_matched_false_alarm_power_includes_cutoff_ties(self):
        trials = 15_000
        rows = calculate(trials=trials, seed=123, match_false_alarm=True)
        power = {"pooled": 0.119746914204, "U2": 0.222858076164, "U4": 0.222858076164}
        for row in rows:
            self.assertAlmostEqual(row["null_alpha_exact"], ALPHA, places=12)
            self.assertGreater(row["cutoff_tie_probability"], 0)
            self.assertLess(row["cutoff_tie_probability"], 1)
            exact = row["power_exact"]
            if row["f"] == 0:
                self.assertAlmostEqual(exact, ALPHA, places=12)
            if row["f"] == 0.025 and row["r_Z"] == 0.5:
                self.assertAlmostEqual(exact, power[row["test"]], places=10)
                sampling_error = np.sqrt(exact * (1 - exact) / trials)
                self.assertLessEqual(abs(exact - row["power_monte_carlo"]), 5 * sampling_error)


if __name__ == "__main__":
    unittest.main()
