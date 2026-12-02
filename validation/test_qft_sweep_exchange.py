from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quantum_study.qft_exchange import (
    RECOVERY_CONFIDENCE,
    _intercept_leg_sticky,
    simulate_paired_paths,
    simulate_paths,
)
from quantum_study.qft_sweep import MODES, RESULT_TABLES, _compile_outputs, _final_write, _fit
from quantum_study.qft_sweep_grid import (
    PUBLISHED_RESULTS, SWEEP_PROFILES, build_settings, group_settings,
)
from quantum_study.qft_sweep_scoring import (
    make_schedule_catalog, recovery_declarations, summarize_paired,
)


class QFTSweepExchangeTests(unittest.TestCase):
    def test_published_profile_reconstructs_all_original_setting_ids(self):
        with (PUBLISHED_RESULTS / "manifest.json").open(encoding="utf-8") as source:
            rows = json.load(source)["settings"]
        settings = build_settings()
        ids = [s.setting_id for s in settings]
        self.assertEqual(ids, [row["setting_id"] for row in rows])
        self.assertEqual([s.confirmation for s in settings], [row["confirmation"] for row in rows])
        # This digest pins the approved study order independently of the file
        # that both the test fixture and the loader read.
        self.assertEqual(sha256("\n".join(ids).encode()).hexdigest(),
                         "f12f65b5d1d4c9b2b7c0202cee5a20f652d9f372db4a248b9d318613f7bdeb59")
        self.assertEqual(sha256("\n".join(group_settings(settings)).encode()).hexdigest(),
                         "e9275a61aa4c0f25c0beca96a6d1449257e9ff23c4b4783e0368b7470e498838")

    def test_custom_profile_expands_axes_and_enforces_the_four_qubit_limit(self):
        custom = {
            **SWEEP_PROFILES["comparison"],
            "block_qubits": (1, 4), "attempts": (20, 100),
            "eve_z_probabilities": ((0.2,), (0.1, 0.9)),
            "intercept_probabilities": (0.015,),
        }
        with patch.dict(SWEEP_PROFILES, {"test": custom}):
            settings = build_settings("test")
            self.assertEqual(len(settings), 8)
            self.assertEqual({(s.block_qubits, s.attempts) for s in settings},
                             {(1, 20), (1, 100), (4, 20), (4, 100)})
            self.assertEqual({s.eve_z_probabilities for s in settings}, {(0.2,), (0.1, 0.9)})
            custom["block_qubits"] = (8,)
            with self.assertRaisesRegex(ValueError, "1, 2, or 4"):
                build_settings("test")

    def test_custom_profile_rejects_duplicate_rates_with_distinct_labels_or_types(self):
        for name in ("Baseline", "Alias"):
            custom = {
                **SWEEP_PROFILES["comparison"],
                "noise_profiles": (("Baseline", 0, 0.038), (name, 0.0, 0.038)),
            }
            with patch.dict(SWEEP_PROFILES, {"test": custom}):
                with self.assertRaisesRegex(ValueError, "without duplicates"):
                    build_settings("test")

    def test_calibration_groups_separate_incompatible_schedule_families(self):
        [base, *_] = build_settings("comparison")
        settings = [replace(base, study=study) for study in ("width", "stress", "mixed")]
        groups = group_settings(settings)
        self.assertEqual(len(groups), 2)
        for members in groups.values():
            catalogs = [set(make_schedule_catalog(member, 16, 7)) for member in members]
            self.assertTrue(all(keys == catalogs[0] for keys in catalogs))

    def test_proposal_schedule_uses_actual_attempt_cap_and_whole_attempt_looks(self):
        schedules = make_schedule_catalog({"study": "proposal", "attempts": 13}, 2, 51)
        self.assertNotIn("checks_final_100", schedules)
        self.assertIn("checks_scheduled_50", schedules)
        full = schedules["attempt_25_50_100"]
        self.assertEqual(full.budget, 52)
        np.testing.assert_array_equal(full.looks, [[16, 28, 52], [16, 28, 52]])

    def test_sweep_fits_both_modes_at_the_configured_false_alarm_target(self):
        setting = {"study": "proposal", "attempts": 13}
        data = {mode: {"check_errors": np.zeros((4, 52))} for mode in MODES}
        fitted = _fit(setting, "test", 4, data, target_false_alarm=0.17)
        for mode in MODES:
            rule = fitted[mode]["Pooled check errors", "attempt_25_50_100"]
            self.assertAlmostEqual(rule.tie_probability, 0.17)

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
                def summed(name):
                    return paths[name].reshape(16, 3, 4).sum(axis=-1)

                np.testing.assert_array_equal(summed("check_error_increments"), paths["check_errors"])
                for score in ("joint_score", "prepared_state_score"):
                    np.testing.assert_allclose(
                        summed(f"{score}_increments"), paths[score], atol=1e-14, rtol=0,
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
        endpoints = {
            "Ideal": ((0.0, 0.0), 401),
            "Informed": ((0.2, 0.3), 402),
        }
        paired = simulate_paired_paths(
            np.random.default_rng(301),
            endpoint_modes={name: values[0] for name, values in endpoints.items()},
            endpoint_rngs={name: np.random.default_rng(values[1])
                           for name, values in endpoints.items()},
            **settings,
        )
        twins = {
            name: simulate_paths(
                np.random.default_rng(301),
                readout_errors=readout, endpoint_rng=np.random.default_rng(seed),
                **settings,
            )
            for name, (readout, seed) in endpoints.items()
        }
        self.assertIs(paired["Ideal"]["posterior"], paired["Informed"]["posterior"])
        for name in paired:
            self.assertEqual(paired[name].keys(), twins[name].keys())
            for field in paired[name]:
                np.testing.assert_array_equal(paired[name][field], twins[name][field])
            self.assertNotIn("bit_posterior", paired[name])

    def test_named_score_rates_share_physics_and_leave_default_unchanged(self):
        settings = dict(
            trials=16, qubits=2, q_z=0.002, q_x=0.038, attempts=2,
            include_prepared_state=True, include_check_increments=True,
            include_bit_posterior=False,
            intercept_probability=1.0, eve_z_probabilities=(0.0,),
        )
        default = simulate_paired_paths(
            np.random.default_rng(451), endpoint_modes={"known": (0.0, 0.0)},
            endpoint_rngs={"known": np.random.default_rng(452)}, **settings,
        )["known"]
        self.assertTrue(np.any(default["posterior"] != 1 / 16))
        compared = simulate_paired_paths(
            np.random.default_rng(451),
            endpoint_modes={"known": (0.0, 0.0), "estimated": (0.0, 0.0)},
            endpoint_rngs={
                "known": np.random.default_rng(452),
                "estimated": np.random.default_rng(453),
            },
            score_rates={"known": (0.002, 0.038), "estimated": (0.01, 0.02)},
            **settings,
        )
        for field in default:
            np.testing.assert_array_equal(default[field], compared["known"][field])
        for field in (
            "secret", "check_errors", "check_error_increments",
            "final_key_agrees", "posterior",
        ):
            np.testing.assert_array_equal(compared["known"][field], compared["estimated"][field])
        self.assertFalse(np.array_equal(
            compared["known"]["prepared_state_score"],
            compared["estimated"]["prepared_state_score"],
        ))
        with self.assertRaises(ValueError):
            simulate_paired_paths(
                np.random.default_rng(451), endpoint_modes={"bad": (0.0, 0.0)},
                endpoint_rngs={"bad": np.random.default_rng(452)},
                score_rates={"bad": (np.nan, 0.01)}, **settings,
            )

    def test_recovery_confidence_override_preserves_default_and_changes_declarations(self):
        settings = dict(
            trials=16, qubits=2, q_z=0.002, q_x=0.038, attempts=3,
            intercept_probability=0.2, eve_z_probabilities=(0.1, 0.9),
        )
        default = simulate_paths(np.random.default_rng(471), **settings)
        explicit = simulate_paths(
            np.random.default_rng(471), recovery_confidence=RECOVERY_CONFIDENCE, **settings,
        )
        for field in default:
            np.testing.assert_array_equal(default[field], explicit[field])

        maxima = np.array([[0.96, 0.995, 0.9995], [0.94, 0.98, 0.998]])
        posterior = np.repeat(((1 - maxima) / 15)[..., None], 16, axis=-1)
        posterior[0, :, 3] = maxima[0]
        posterior[1, :, 4] = maxima[1]
        for confidence, attempts, guesses in (
            (0.95, [1, 2], [3, 4]),
            (0.99, [2, 3], [3, 4]),
            (0.999, [3, 4], [3, -1]),
        ):
            actual = recovery_declarations(posterior, 3, confidence)
            np.testing.assert_array_equal(actual[0], attempts)
            np.testing.assert_array_equal(actual[1], guesses)
        for invalid in (0, 1, np.nan, [0.99]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                recovery_declarations(posterior, 3, invalid)

    def test_balanced_secret_input_is_exact_and_requires_full_cycles(self):
        settings = dict(qubits=2, q_z=0.0, q_x=0.0, attempts=1, balanced_secrets=True)
        paths = simulate_paths(
            np.random.default_rng(501), trials=32, include_posterior=False, **settings,
        )
        np.testing.assert_array_equal(np.bincount(paths["secret"]), 2)
        with self.assertRaises(ValueError):
            simulate_paths(
                np.random.default_rng(501), trials=17, **settings,
            )

    def test_sticky_basis_redraws_after_every_passing_signal(self):
        trials, signals = 64, 3
        p_z = (0.1, 0.9)
        initial = np.tile([0, 1], (trials, 1)).astype(np.int8)
        actual = initial.copy()
        expected = initial.copy()
        actual_rng = np.random.default_rng(601)
        expected_rng = np.random.default_rng(601)
        interception = np.linspace(0, 1, trials)
        states = np.tile(
            np.array([1, 1], dtype=complex) / np.sqrt(2),
            (trials, signals, 1),
        )

        for _ in range(2):
            records = _intercept_leg_sticky(
                states.copy(), actual_rng, interception, p_z, 0.1,
                actual, keep_first=False,
            )
            intercepted = np.zeros((trials, signals), dtype=bool)
            for signal in range(signals):
                for eve, probability_z in enumerate(p_z):
                    hit = expected_rng.random(trials) < interception
                    intercepted[:, signal] |= hit
                    expected_rng.random(hit.sum())  # The measurement draw on intercepted signals.
                    redraw = expected_rng.random(trials) < 0.1
                    expected[redraw, eve] = (
                        expected_rng.random(redraw.sum()) >= probability_z
                    )

            np.testing.assert_array_equal(records != -1, intercepted)
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue(intercepted.any() and not intercepted.all())
        self.assertTrue((actual != initial).any())

    def test_per_check_output_is_limited_to_proposal_widths(self):
        with self.assertRaises(ValueError):
            simulate_paths(
                np.random.default_rng(701), trials=4, qubits=8,
                q_z=0.0, q_x=0.0, attempts=1,
                include_check_increments=True,
            )

    def test_paired_summary_rejects_mismatched_trial_shapes(self):
        setting = build_settings("comparison")[0]
        schedule = "attempt_25_50_100"
        schedules = make_schedule_catalog(setting, 2, 0)
        key = ("Pooled check errors", schedule, "reject")
        ideal = {key: {"bob_alarm_first": [True, False]}}
        hardware = {key: {"bob_alarm_first": [True]}}
        with self.assertRaisesRegex(ValueError, "per shared trial"):
            summarize_paired(setting, 4, schedules, ideal, hardware)

    def test_publication_failure_leaves_no_partial_dataset(self):
        setting = build_settings("comparison")[0]
        manifest = {"settings": [setting.fields()]}
        with TemporaryDirectory() as folder:
            work = Path(folder)
            output = work / "results"
            _final_write(work / f"{setting.setting_id}.json.gz", {
                name: [{"setting_id": setting.setting_id, "trials": 2}] for name in RESULT_TABLES
            })
            original_write = pd.DataFrame.to_csv

            def fail_second(frame, path, *args, **kwargs):
                if path.name == "paired.csv.gz":
                    raise OSError("simulated write failure")
                return original_write(frame, path, *args, **kwargs)

            with patch.object(pd.DataFrame, "to_csv", fail_second):
                with self.assertRaisesRegex(OSError, "simulated write failure"):
                    _compile_outputs([setting], work, output, manifest)
            self.assertFalse(output.exists())
            _compile_outputs([setting], work, output, manifest)
            _compile_outputs([setting], work, output, manifest)
            (output / "paired.csv.gz").write_bytes(b"bad replacement")
            with self.assertRaises(FileExistsError):
                _compile_outputs([setting], work, output, manifest)

    def test_plot_rejects_duplicate_and_missing_detector_rows(self):
        from validation.plot_qft_sweep import load_tables, proposal_comparison

        summary, paired, _ = load_tables(PUBLISHED_RESULTS)
        matching_summary, matching_pairs, _, _ = proposal_comparison(summary, paired)
        setting_id = matching_pairs["setting_id"].iloc[0]
        matching_summary = matching_summary[matching_summary["setting_id"].eq(setting_id)]
        matching_pairs = matching_pairs[matching_pairs["setting_id"].eq(setting_id)]
        duplicate = pd.concat([matching_summary, matching_summary.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            proposal_comparison(duplicate, matching_pairs)
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            proposal_comparison(matching_summary, matching_pairs.iloc[1:])


if __name__ == "__main__":
    unittest.main()
