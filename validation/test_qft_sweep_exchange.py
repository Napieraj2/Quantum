import unittest

import numpy as np

from quantum_study.qft_exchange import (
    _intercept_leg_sticky,
    simulate_paired_paths,
    simulate_paths,
)


class QFTSweepExchangeTests(unittest.TestCase):
    def test_proposal_check_increments_sum_to_attempt_statistics(self):
        for qubits in (2, 4):
            modes = simulate_paired_paths(
                np.random.default_rng(101),
                endpoint_modes={"Ideal": (0.0, 0.0), "Informed": (0.07, 0.19)},
                endpoint_rngs={
                    "Ideal": np.random.default_rng(201),
                    "Informed": np.random.default_rng(202),
                },
                trials=16,
                qubits=qubits,
                q_z=0.002,
                q_x=0.038,
                attempts=3,
                intercept_probability=0.1,
                eve_z_probabilities=(0.1, 0.9),
                include_prepared_state=True,
                include_check_increments=True,
                balanced_secrets=True,
                redraw_probability=0.1,
            )
            for paths in modes.values():
                shape = (16, 3, 4)
                np.testing.assert_array_equal(
                    paths["check_error_increments"].reshape(shape).sum(axis=-1),
                    paths["check_errors"],
                )
                np.testing.assert_allclose(
                    paths["joint_score_increments"].reshape(shape).sum(axis=-1),
                    paths["joint_score"],
                    atol=1e-14,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    paths["prepared_state_score_increments"].reshape(shape).sum(axis=-1),
                    paths["prepared_state_score"],
                    atol=1e-14,
                    rtol=0,
                )

    def test_paired_modes_match_independent_twins_without_changing_eve(self):
        settings = dict(
            trials=16,
            qubits=2,
            q_z=0.002,
            q_x=0.038,
            attempts=4,
            intercept_probability=0.2,
            eve_z_probabilities=(0.1, 0.9),
            include_prepared_state=True,
            include_check_increments=True,
            balanced_secrets=True,
            redraw_probability=0.1,
            include_bit_posterior=False,
        )
        paired = simulate_paired_paths(
            np.random.default_rng(301),
            endpoint_modes={"Ideal": (0.0, 0.0), "Informed": (0.2, 0.3)},
            endpoint_rngs={
                "Ideal": np.random.default_rng(401),
                "Informed": np.random.default_rng(402),
            },
            **settings,
        )
        twins = {
            "Ideal": simulate_paths(
                np.random.default_rng(301),
                readout_errors=(0.0, 0.0),
                endpoint_rng=np.random.default_rng(401),
                **settings,
            ),
            "Informed": simulate_paths(
                np.random.default_rng(301),
                readout_errors=(0.2, 0.3),
                endpoint_rng=np.random.default_rng(402),
                **settings,
            ),
        }
        self.assertIs(paired["Ideal"]["posterior"], paired["Informed"]["posterior"])
        for name in paired:
            self.assertEqual(paired[name].keys(), twins[name].keys())
            for field in paired[name]:
                np.testing.assert_array_equal(paired[name][field], twins[name][field])
            self.assertNotIn("bit_posterior", paired[name])

    def test_balanced_secret_input_is_exact_and_requires_full_cycles(self):
        paths = simulate_paths(
            np.random.default_rng(501), trials=32, qubits=2,
            q_z=0.0, q_x=0.0, attempts=1, include_posterior=False,
            balanced_secrets=True,
        )
        np.testing.assert_array_equal(np.bincount(paths["secret"]), 2)
        with self.assertRaises(ValueError):
            simulate_paths(
                np.random.default_rng(501), trials=17, qubits=2,
                q_z=0.0, q_x=0.0, attempts=1,
                balanced_secrets=True,
            )

    def test_sticky_basis_redraws_after_every_passing_signal(self):
        trials, signals = 64, 3
        p_z = (0.1, 0.9)
        initial = np.tile([0, 1], (trials, 1)).astype(np.int8)
        actual = initial.copy()
        expected = initial.copy()
        actual_rng = np.random.default_rng(601)
        expected_rng = np.random.default_rng(601)
        states = np.tile(
            np.array([1, 1], dtype=complex) / np.sqrt(2),
            (trials, signals, 1),
        )

        for _ in range(2):
            records = _intercept_leg_sticky(
                states.copy(), actual_rng, np.zeros(trials), p_z, 0.1,
                actual, keep_first=False,
            )
            np.testing.assert_array_equal(records, -1)
            for _signal in range(signals):
                for eve, probability_z in enumerate(p_z):
                    expected_rng.random(trials)  # No-hit draw.
                    redraw = expected_rng.random(trials) < 0.1
                    expected[redraw, eve] = (
                        expected_rng.random(redraw.sum()) >= probability_z
                    )

        np.testing.assert_array_equal(actual, expected)
        self.assertTrue((actual != initial).any())

    def test_per_check_output_is_limited_to_proposal_widths(self):
        with self.assertRaises(ValueError):
            simulate_paths(
                np.random.default_rng(701), trials=4, qubits=8,
                q_z=0.0, q_x=0.0, attempts=1,
                include_check_increments=True,
            )


if __name__ == "__main__":
    unittest.main()
