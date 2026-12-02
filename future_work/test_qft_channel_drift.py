import unittest

import numpy as np

from future_work.qft_channel_drift import (
    _compose_pauli_channels,
    _cumulative_residuals,
    _sample_check_scores,
    _sample_noise_multipliers,
    compare_alarm_policies,
    plot_alarm_curves,
    run_qft_channel_drift_demo,
)


class QFTChannelDriftTests(unittest.TestCase):
    def test_composed_channel_matches_sequential_coherence_maps(self):
        coherence = np.array([0.2 + 0.3j, -0.1 + 0.4j])
        channels = ((0.002, 0.038), (0.01125, 0.00125), (0.00125, 0.01125))
        sequential = coherence.copy()
        for q_z, q_x in channels:
            sequential = (1 - q_z - 2 * q_x) * sequential + q_z * sequential.conj()
        q_z, q_x = _compose_pauli_channels(channels)
        combined = (1 - q_z - 2 * q_x) * coherence + q_z * coherence.conj()
        np.testing.assert_allclose(combined, sequential, atol=2e-16, rtol=0)

    def test_adaptive_center_only_changes_later_looks(self):
        observed = np.array([[12.0, 14.0, 8.0]])
        result = _cumulative_residuals(observed, 10.0, 0.5)
        np.testing.assert_array_equal(result, [[2.0, 5.0, 0.5]])

    def test_identical_policies_have_identical_alarms(self):
        calibration = np.zeros((200, 10))
        summary, curves = compare_alarm_policies(
            calibration, {"Stationary": calibration}, update_weight=0.0,
        )
        self.assertEqual(summary.loc[0, "alarm_count"], summary.loc[1, "alarm_count"])
        self.assertEqual(summary.loc[1, "fixed_only"], 0)
        self.assertEqual(curves["attempt"].tolist(), [5, 10, 5, 10])

    def test_drift_is_seeded_and_time_correlated(self):
        levels = _sample_noise_multipliers(np.random.default_rng(3), 500, 32)
        replay = _sample_noise_multipliers(np.random.default_rng(3), 500, 32)
        np.testing.assert_array_equal(levels, replay)
        correlation = np.corrcoef(levels[:-1].ravel(), levels[1:].ravel())[0, 1]
        self.assertGreater(correlation, 0.9)

    def test_demo_returns_all_conditions_and_absolute_attempts(self):
        summary, curves = run_qft_channel_drift_demo(
            trials=8, calibration_trials=16, attempt_cap=20,
        )
        self.assertEqual(set(summary["condition"]), {
            "Stable noise", "Drifting noise", "Interception",
            "Drift and interception",
        })
        self.assertEqual(curves["attempt"].unique().tolist(), [5, 10, 15, 20])

    def test_check_sampler_rejects_nonfinite_rates(self):
        with self.assertRaisesRegex(ValueError, "probabilities must be finite"):
            _sample_check_scores(
                np.random.default_rng(17), 2, [[np.nan, 0.038]], (0.002, 0.038),
            )

    def test_plot_displays_every_condition(self):
        import matplotlib.pyplot as plt

        sample = np.zeros((8, 5))
        cases = {f"Condition {i}": sample for i in range(5)}
        _, curves = compare_alarm_policies(sample, cases)
        fig = plot_alarm_curves(curves)
        self.addCleanup(plt.close, fig)
        self.assertEqual([axis.get_title() for axis in fig.axes], list(cases))


if __name__ == "__main__":
    unittest.main()
