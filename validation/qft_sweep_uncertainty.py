"""Check fixed-grid recovery uncertainty and calibration in the saved sweep.

Run from the repository root with python -m validation.qft_sweep_uncertainty.
The paired sweep table links readout modes within a detector. It does not
contain joint outcomes across detectors. Subtract simultaneous marginal
bounds to cover detector contrasts regardless of that dependence.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from quantum_study.alarm_statistics import bernoulli_interval
from quantum_study.qft_sweep_scoring import (
    DETECTOR_FIELDS, PROPOSAL_CHECK_BUDGETS, TARGET_FALSE_ALARM,
)


SUMMARY = Path(__file__).resolve().parents[1] / "results/qft_readout_sweep/summary.csv.gz"
ATTEMPT_SCHEDULE = "attempt_25_50_100"
CELLS = ["schedule", "retained_check_budget", "mode", "detector"]
CALIBRATION_GROUP = ["block_qubits", "q_z", "q_x"]
ALPHA = 0.05


def _check_design(rows):
    schedules = {(ATTEMPT_SCHEDULE, 400)} | {
        (schedule, budget)
        for schedule in ("checks_final", "checks_scheduled")
        for budget in PROPOSAL_CHECK_BUDGETS
    }
    modes = ("ideal", "hardware_informed")
    expected = {(schedule, budget, mode, detector)
                for schedule, budget in schedules for mode in modes for detector in DETECTOR_FIELDS}
    if set(rows[CELLS].itertuples(index=False, name=None)) != expected:
        raise ValueError("summary does not contain the complete proposal schedule, mode, and detector grid")
    if rows.duplicated(["setting_id", *CELLS]).any() or (
        rows.groupby("setting_id").size() != len(expected)
    ).any():
        raise ValueError("each setting must appear exactly once in each comparison cell")
    if rows["trials"].nunique() != 1:
        raise ValueError("the fixed-grid comparison requires equal sessions per setting")


def _add_bounds(table, count, total, label):
    """Simultaneous marginals for a family, conditional on the fixed fitted rules."""
    denominators = table[total]
    if denominators.nunique() != 1:
        raise ValueError(f"unequal denominators for {label}")
    tail = ALPHA / (2 * len(table))
    lower, upper = bernoulli_interval(
        table[count].to_numpy(), int(denominators.iloc[0]), tail_probability=tail,
    )
    table[f"{label}_rate"] = table[count] / denominators
    table[f"{label}_lower"] = lower
    table[f"{label}_upper"] = upper


def analyze(summary=SUMMARY, fit_trials=10_000):
    columns = [*CELLS, *CALIBRATION_GROUP, "study", "cohort", "policy", "fit_trials",
               "setting_id", "trials", "correct_recovery", "noise_trials", "noise_alarm_count"]
    rows = pd.read_csv(summary, usecols=columns)
    rows = rows.loc[
        (rows["study"] == "proposal") & (rows["cohort"] == "screen")
        & (rows["policy"] == "reject") & (rows["fit_trials"] == fit_trials)
    ]
    _check_design(rows)

    recovery = rows.groupby(CELLS).agg(
        settings=("setting_id", "size"), attack_trials=("trials", "sum"),
        recoveries=("correct_recovery", "sum"),
    )
    # A calibration group reuses one noise holdout across all attack settings.
    group_keys = CELLS + CALIBRATION_GROUP
    counts = rows[[*group_keys, "noise_trials", "noise_alarm_count"]].drop_duplicates()
    if counts.duplicated(group_keys).any() or counts["noise_trials"].nunique() != 1:
        raise ValueError("inconsistent noise holdout counts within the calibration design")
    noise = counts.groupby(CELLS).agg(
        groups=("noise_trials", "size"), noise_trials=("noise_trials", "sum"),
        false_alarms=("noise_alarm_count", "sum"),
    )
    margins = recovery.join(noise).reset_index()
    _add_bounds(margins, "recoveries", "attack_trials", "recovery")
    _add_bounds(margins, "false_alarms", "noise_trials", "false_alarm")

    rates = margins.set_index(CELLS)
    comparisons = []
    for first, second in combinations(reversed(DETECTOR_FIELDS), 2):
        left = rates.xs(first, level="detector")
        right = rates.xs(second, level="detector")
        comparisons.append(pd.DataFrame({
            "first_detector": first,
            "second_detector": second,
            "difference": left["recovery_rate"] - right["recovery_rate"],
            "difference_lower": left["recovery_lower"] - right["recovery_upper"],
            "difference_upper": left["recovery_upper"] - right["recovery_lower"],
        }))
    contrasts = pd.concat(comparisons).reset_index()

    counts["false_alarm_rate"] = counts["noise_alarm_count"] / counts["noise_trials"]
    counts["p_value"] = [
        binomtest(alarms, trials, p=TARGET_FALSE_ALARM).pvalue
        for alarms, trials in zip(counts["noise_alarm_count"], counts["noise_trials"])
    ]
    counts = counts.sort_values("p_value", kind="stable").reset_index(drop=True)
    # Holm controls the familywise error rate even though rules share sessions.
    counts["holm_p_value"] = np.minimum(
        1, np.maximum.accumulate(counts["p_value"] * (len(counts) - counts.index)),
    )
    return margins, contrasts, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--fit-trials", type=int, choices=[1_000, 10_000], default=10_000)
    args = parser.parse_args()
    margins, contrasts, calibration = analyze(args.summary, args.fit_trials)
    print(f"Proposal screening trials with {args.fit_trials:,} sessions per cutoff fit.")
    print("Bounds condition on the grid, balanced secret allocation, and fitted rules.")
    print("Recovery and aggregate false alarms form separate simultaneous 95% families.")
    print("The same trials contribute to multiple detectors, modes, and schedules.")
    print("Recovery rates per million and false-alarm rates in percent.")
    for field in ("rate", "lower", "upper"):
        margins[f"recovery_{field}"] *= 1e6
        margins[f"false_alarm_{field}"] *= 100
    print(margins.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    headline = contrasts.loc[contrasts["schedule"] == ATTEMPT_SCHEDULE].copy()
    headline[["difference", "difference_lower", "difference_upper"]] *= 1e6
    print("\nPairwise recovery-rate differences per million, 100-attempt schedule.")
    print(headline.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    departures = calibration.loc[calibration["holm_p_value"] <= ALPHA]
    print(f"\n{len(departures)} of {len(calibration)} group tests depart from "
          f"{TARGET_FALSE_ALARM:.0%} after Holm correction.")
    print(departures.to_string(index=False))


if __name__ == "__main__":
    main()
