"""Check fixed-grid recovery uncertainty and calibration in the saved sweep.

Run from the repository root with python -m validation.qft_sweep_uncertainty.
Table 1 uses the proposal screen cohort, reject policy, 100 attempts,
schedule attempt_25_50_100, budget 400 retained checks, and 10,000 fit trials.
Use --headline-calibration-csv to export the individual noise-only groups.
The paired sweep table links readout modes within a detector. It does not
contain joint outcomes across detectors. Subtract simultaneous marginal
bounds to cover detector contrasts regardless of that dependence.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from quantum_study.alarm_statistics import bernoulli_interval
from quantum_study.qft_sweep_scoring import (
    DETECTOR_FIELDS, PROPOSAL_CHECK_BUDGETS, TARGET_FALSE_ALARM,
)


SUMMARY = Path(__file__).resolve().parents[1] / "results/qft_readout_sweep/summary.csv.gz"
ATTEMPT_SCHEDULE = "attempt_25_50_100"
TABLE_ONE_FILTER = {
    "study": "proposal", "cohort": "screen", "policy": "reject", "attempts": 100,
    "schedule": ATTEMPT_SCHEDULE, "retained_check_budget": 400, "fit_trials": 10_000,
}
CELLS = ["schedule", "retained_check_budget", "mode", "detector"]
CALIBRATION_GROUP = ["block_qubits", "q_z", "q_x"]
ALPHA = 0.05
PRACTICAL_BAND = (0.045, 0.055)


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


def _load_summary(summary):
    columns = [*CELLS, *CALIBRATION_GROUP, "study", "cohort", "policy", "attempts", "fit_trials",
               "setting_id", "trials", "correct_recovery", "noise_trials", "noise_alarm_count"]
    return pd.read_csv(summary, usecols=columns)


def _table_one_counts(rows):
    """Show the intended Table 1 counts and plausible wider selections."""
    base = {field: value for field, value in TABLE_ONE_FILTER.items()
            if field not in ("fit_trials", "cohort")}
    rows = rows.loc[
        rows[list(base)].eq(pd.Series(base)).all(axis=1)
        & rows["cohort"].isin(("screen", "combined"))
        & rows["fit_trials"].isin((1_000, TABLE_ONE_FILTER["fit_trials"]))
    ]
    screen = rows["cohort"].eq("screen")
    large_fit = rows["fit_trials"].eq(TABLE_ONE_FILTER["fit_trials"])
    combined_settings = rows.loc[large_fit & rows["cohort"].eq("combined"), "setting_id"]
    selections = {
        "Table 1": rows.loc[screen & large_fit],
        "1,000-trial fit only": rows.loc[screen & ~large_fit],
        "Replace matching screen with combined": rows.loc[
            large_fit & (~screen | ~rows["setting_id"].isin(combined_settings))
        ],
        "Sum overlapping screen and combined": rows.loc[large_fit],
        "Sum fits on the same screen paths": rows.loc[screen],
        "Sum both fits and both cohorts": rows,
    }
    return pd.concat(
        {name: subset.groupby(["mode", "detector"]).agg(
            settings=("setting_id", "nunique"), summed_trials=("trials", "sum"),
            recoveries=("correct_recovery", "sum"),
        ) for name, subset in selections.items()},
        names=["selection"],
    ).reset_index()


def analyze(summary=SUMMARY, fit_trials=10_000):
    return _analyze_rows(_load_summary(summary), fit_trials)


def _analyze_rows(rows, fit_trials):
    rows = rows.loc[
        (rows["study"] == "proposal") & (rows["cohort"] == "screen")
        & (rows["policy"] == "reject") & (rows["attempts"] == TABLE_ONE_FILTER["attempts"])
        & (rows["fit_trials"] == fit_trials)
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


def _exact_interval(counts, trials, tail):
    """Equal-tailed Clopper–Pearson bounds, including the zero/full cases."""
    lower = np.where(counts == 0, 0, beta.ppf(tail, counts, trials - counts + 1))
    upper = np.where(counts == trials, 1, beta.isf(tail, counts + 1, trials - counts))
    return lower, upper


def _headline_calibration(calibration, fit_trials):
    groups = calibration.loc[
        calibration["schedule"].eq(TABLE_ONE_FILTER["schedule"])
        & calibration["retained_check_budget"].eq(TABLE_ONE_FILTER["retained_check_budget"])
    ].copy()
    ordered = [*CALIBRATION_GROUP, "mode", "detector"]
    groups = groups.sort_values(ordered).reset_index(drop=True)
    counts, trials = groups["noise_alarm_count"], groups["noise_trials"]
    # Unlike the across-grid margins, each group has a common Bernoulli rate.
    groups["exact_95_lower"], groups["exact_95_upper"] = _exact_interval(counts, trials, ALPHA / 2)
    # This family covers only the exported headline cells. Holm below retains
    # the original family of every schedule, detector, readout, and group.
    groups["simultaneous_95_lower"], groups["simultaneous_95_upper"] = _exact_interval(
        counts, trials, ALPHA / (2 * len(groups)),
    )
    groups["simultaneous_interval_family_size"] = len(groups)
    groups["holm_family_size"] = len(calibration)
    groups["exact_target"] = TARGET_FALSE_ALARM
    groups["within_4_5_to_5_5_pct"] = groups["false_alarm_rate"].between(*PRACTICAL_BAND)
    for field, value in TABLE_ONE_FILTER.items():
        groups[field] = fit_trials if field == "fit_trials" else value
    return groups[[*TABLE_ONE_FILTER, *ordered, "noise_trials", "noise_alarm_count", "false_alarm_rate",
                   "exact_95_lower", "exact_95_upper", "simultaneous_95_lower",
                   "simultaneous_95_upper", "simultaneous_interval_family_size", "exact_target",
                   "p_value", "holm_p_value", "holm_family_size", "within_4_5_to_5_5_pct"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--fit-trials", type=int, choices=[1_000, 10_000], default=10_000)
    parser.add_argument("--headline-calibration-csv", type=Path,
                        help="write the headline per-group rates and intervals to this file")
    args = parser.parse_args()
    rows = _load_summary(args.summary)
    margins, contrasts, calibration = _analyze_rows(rows, args.fit_trials)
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

    print("\nTable 1 selection: " + ", ".join(f"{key}={value}" for key, value in TABLE_ONE_FILTER.items()))
    print("Adding combined rows repeats their screen cohort. Adding fit sizes repeats physical paths.")
    print(_table_one_counts(rows).to_string(index=False))

    groups = _headline_calibration(calibration, args.fit_trials)
    point_estimates_in_band = groups["within_4_5_to_5_5_pct"].sum()
    print(f"\n{point_estimates_in_band} of {len(groups)} headline group point estimates "
          f"are within the inclusive 4.5–5.5% band ({point_estimates_in_band / len(groups):.2%}).")
    print(groups.groupby(["mode", "detector"])["within_4_5_to_5_5_pct"].agg(
        within_band="sum", groups="size",
    ).to_string())
    extrema = groups.loc[[groups["false_alarm_rate"].idxmin(), groups["false_alarm_rate"].idxmax()]]
    print("Extrema with pointwise exact 95% intervals (rates as proportions):")
    print(extrema[[*CALIBRATION_GROUP, "mode", "detector", "noise_alarm_count", "noise_trials",
                   "false_alarm_rate", "exact_95_lower", "exact_95_upper"]].to_string(index=False))
    if args.headline_calibration_csv:
        groups.to_csv(args.headline_calibration_csv, index=False, float_format="%.12g")
        print(f"Wrote {len(groups)} headline calibration rows to {args.headline_calibration_csv}")


if __name__ == "__main__":
    main()
