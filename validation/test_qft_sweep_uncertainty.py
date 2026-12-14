"""Protect the published fixed-grid comparison from incomplete CSV exports."""

import unittest

import numpy as np

from validation.qft_sweep_uncertainty import SUMMARY, _check_design, _load_summary, analyze


class QFTUncertaintyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = _load_summary(SUMMARY)
        cls.screen = rows.loc[
            rows.study.eq("proposal") & rows.cohort.eq("screen") & rows.policy.eq("reject")
            & rows.attempts.eq(100) & rows.fit_trials.eq(10_000)
        ]

    def test_published_screen_uses_all_settings_and_distinct_holdouts(self):
        margins, _, _ = analyze()
        self.assertEqual(len(margins), 42)
        self.assertTrue(margins.settings.eq(1_080).all())
        self.assertTrue(margins.attack_trials.eq(1_105_920).all())
        self.assertTrue(margins.noise_trials.eq(81_920).all())

    def test_missing_setting_is_detected_even_if_other_cells_are_complete(self):
        first = self.screen.setting_id.iloc[0]
        with self.assertRaisesRegex(ValueError, "published proposal"):
            _check_design(self.screen.loc[self.screen.setting_id.ne(first)])

    def test_incorrect_calibration_group_is_detected(self):
        rows = self.screen.copy()
        rows.loc[rows.index[0], "q_z"] = 0.99
        with self.assertRaisesRegex(ValueError, "published proposal"):
            _check_design(rows)

    def test_invalid_counts_are_rejected_before_aggregation(self):
        for column, value in (
            ("correct_recovery", np.nan), ("trials", np.nan),
            ("correct_recovery", -1), ("correct_recovery", 1_025),
            ("noise_alarm_count", 0.5), ("noise_trials", 0),
        ):
            with self.subTest(column=column, value=value):
                rows = self.screen.astype({column: float})
                rows.loc[rows.index[0], column] = value
                with self.assertRaisesRegex(ValueError, column):
                    _check_design(rows)
