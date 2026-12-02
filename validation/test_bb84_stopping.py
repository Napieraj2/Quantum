"""Stopping-cost checks for the active BB84 detector study."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from quantum_study.alarm_statistics import standardize
from quantum_study.bb84 import (
    _alarm_outcomes,
    _null_standardization,
    _scores_at_looks,
    bb84_config,
    run_cumulative,
    run_terminal,
)


class BB84StoppingTests(unittest.TestCase):
    def test_strict_tied_and_censored_stops(self):
        scores = np.array([
            [[1.0], [2.0], [3.0]],
            [[1.0], [2.0], [3.0]],
            [[0.0], [1.0], [0.0]],
        ])
        alarmed, stopped = _alarm_outcomes(
            scores, np.array([1.0]), np.array([0.5]),
            np.array([[[0.25]], [[0.75]], [[0.75]]]),
            np.array([25, 50, 100]),
        )
        np.testing.assert_array_equal(alarmed[:, 0], [True, True, False])
        np.testing.assert_array_equal(stopped[:, 0], [25, 50, 100])

    def test_mixed_deterministic_and_noisy_checks_keep_weighted_scale(self):
        fitted = np.array([0.0, 0.0, 0.038, 0.038])
        counts = np.array([[[6, 6, 6, 6]]] * 3)
        errors = np.array([[[0, 0, 1, 0]], [[0, 0, 2, 0]], [[1, 0, 0, 0]]])
        centers, scales = _null_standardization(np.array([24]), fitted)
        one_noisy_state_variance = (1 - 2 * 0.038)**2 / (0.038 * (1 - 0.038))
        np.testing.assert_allclose(scales[0, 1:], np.sqrt(12 * one_noisy_state_variance))
        scores = standardize(_scores_at_looks(counts, errors, fitted), centers, scales)
        self.assertTrue(np.isfinite(scores[:2, 0, 1:]).all())
        self.assertTrue((scores[0, 0, 1:] < scores[1, 0, 1:]).all())
        self.assertTrue(np.isposinf(scores[2, 0, 1:]).all())

    def test_integrated_cost_columns(self):
        config = replace(
            bb84_config("quick"), check_budgets=(20,),
            noise_profiles=(("No noise", 0.0, 0.0),), calibration_sizes=(),
            intercept_fractions=(0.025,), cutoff_trials=40,
            evaluation_trials=40, cumulative_cutoff_trials=40,
            cumulative_evaluation_trials=40,
        )

        def fixed_paths(_rng, looks, fraction, _eve_p_z, *, trials, baseline):
            counts = np.zeros((trials, len(looks), 4), dtype=int)
            counts[:, :, 0] = looks
            errors = np.zeros_like(counts)
            if fraction:
                errors[:, :, 0] = 1
            return counts, errors

        with patch("quantum_study.bb84._sample_looks", side_effect=fixed_paths):
            terminal = run_terminal(config)
            cumulative = run_cumulative(config)
        for results in (terminal, cumulative):
            np.testing.assert_allclose(
                results["expected_transmitted_signals"], 2 * results["mean_retained_checks"],
            )
            np.testing.assert_allclose(
                results["retained_checks_sum"], results["mean_retained_checks"] * results["trials"],
            )
        self.assertTrue((terminal["mean_retained_checks"] == 20).all())
        attacked = cumulative[cumulative["is_attack"]]
        self.assertTrue((attacked["retained_checks_sum"] == 5 * attacked["trials"]).all())


if __name__ == "__main__":
    unittest.main()
