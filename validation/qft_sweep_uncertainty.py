"""Check fixed-grid recovery uncertainty and calibration in the saved sweep.

Run from the repository root with python -m validation.qft_sweep_uncertainty.
The headline detector table uses the proposal screen cohort, reject policy, 100 attempts,
schedule attempt_25_50_100, budget 400 retained checks, and 10,000 fit trials.
Use --headline-calibration-csv to export the individual noise-only groups.
Use --acceptance-by-secret to test whether acceptance varies with the secret
across all four confirmations and replay both fits for the proposal setting.
The paired sweep table links readout modes within a detector. It does not
contain joint outcomes across detectors. Subtract simultaneous marginal
bounds to cover detector contrasts regardless of that dependence.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, chi2_contingency

from quantum_study.alarm_statistics import bernoulli_interval
from quantum_study.qft_sweep_grid import build_settings
from quantum_study.qft_sweep_scoring import (
    DETECTOR_FIELDS, PROPOSAL_CHECK_BUDGETS, TARGET_FALSE_ALARM,
)


SUMMARY = Path(__file__).resolve().parents[1] / "results/qft_readout_sweep/summary.csv.gz"
ATTEMPT_SCHEDULE = "attempt_25_50_100"
ACCEPTANCE_SETTING = "setting-43b88d54ed4809511af5"
TABLE_ONE_FILTER = {
    "study": "proposal", "cohort": "screen", "policy": "reject", "attempts": 100,
    "schedule": ATTEMPT_SCHEDULE, "retained_check_budget": 400, "fit_trials": 10_000,
}
CELLS = ["schedule", "retained_check_budget", "mode", "detector"]
CALIBRATION_GROUP = ["block_qubits", "q_z", "q_x"]
ALPHA = 0.05
PRACTICAL_BAND = (0.045, 0.055)


def _check_design(rows):
    # An entire missing setting leaves a perfectly rectangular but smaller grid.
    # Check its identity and holdout group against the published design.
    planned = {
        (s.setting_id, s.block_qubits, s.q_z, s.q_x)
        for s in build_settings()
        if s.study == "proposal" and s.attempts == TABLE_ONE_FILTER["attempts"]
    }
    observed = rows[["setting_id", *CALIBRATION_GROUP]].drop_duplicates()
    if set(observed.itertuples(index=False, name=None)) != planned:
        raise ValueError("settings and calibration groups must match the published proposal grid")

    # pandas reductions skip missing values. Validate each count before summing.
    for events, total in (("correct_recovery", "trials"), ("noise_alarm_count", "noise_trials")):
        for column in (total, events):
            values = rows[column].to_numpy()
            if (values.dtype.kind not in "iuf" or not np.isfinite(values).all()
                    or (values != np.floor(values)).any()):
                raise ValueError(f"{column} must contain finite whole counts")
        if rows[total].le(0).any():
            raise ValueError(f"{total} must be positive")
        if not rows[events].between(0, rows[total]).all():
            raise ValueError(f"{events} must be between zero and {total}")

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
    """Show the headline detector counts and plausible wider selections."""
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
        "Headline detector table": rows.loc[screen & large_fit],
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
    counts["holm_p_value"] = _holm_adjusted(counts["p_value"])
    counts = counts.sort_values("p_value", kind="stable").reset_index(drop=True)
    return margins, contrasts, counts


def _holm_adjusted(p_values):
    """Adjust the familywise error rate even when comparisons share sessions."""
    ordered = p_values.sort_values(kind="stable")
    scaled = ordered.to_numpy() * np.arange(len(ordered), 0, -1)
    return pd.Series(np.minimum(1, np.maximum.accumulate(scaled)), index=ordered.index)


def acceptance_by_secret():
    """Test the confirmation family using archived counts and the additional proposal fit."""
    from quantum_study import qft_sweep as sweep

    settings = sweep.build_settings()
    confirmations = [setting for setting in settings if setting.confirmation]
    setting = next(setting for setting in confirmations if setting.setting_id == ACCEPTANCE_SETTING)
    name, reference = next(
        (name, group[0]) for name, group in sweep.group_settings(settings).items() if setting in group
    )
    readout, _ = sweep.load_gate_baseline(sweep.BASELINE)
    fits = {
        size: sweep._fit(reference, name, size, sweep._paths(
            reference, name, f"fit-{size}", size, readout,
        ))
        for size in sweep.PROPOSAL_FITS
    }
    paths = next(paths for cohort, paths in sweep._attack_paths(setting, readout) if cohort == "combined")
    schedules, replays = sweep._replay(setting, setting.setting_id, "attack", paths, fits)

    keys = ["setting_id", "fit_trials", "mode", "detector"]
    index = [*keys, "secret"]
    selection = {"cohort": "combined", "policy": "reject", "schedule": ATTEMPT_SCHEDULE}
    archive = pd.read_csv(SUMMARY.with_name("by_secret.csv.gz"),
                          usecols=[*index, *selection, "trials", "accepted"])
    for field, value in selection.items():
        archive = archive.loc[archive[field].eq(value)]
    expected_archive = {
        (confirmation.setting_id, max(fits) if confirmation.study == "proposal"
         else max(sweep.EXTENSION_FITS), mode, detector)
        for confirmation in confirmations for mode in sweep.MODES for detector in DETECTOR_FIELDS
    }
    if set(archive[keys].itertuples(index=False, name=None)) != expected_archive:
        raise ValueError("archive does not contain the planned confirmation comparison cells")
    archive = archive.set_index(index, verify_integrity=True)[["trials", "accepted"]].sort_index()

    secret_values = np.arange(16)
    replay_counts = []
    for size, modes in replays.items():
        for mode, rules in modes.items():
            data = paths[mode]
            secret = data["secret"]
            totals = np.bincount(secret, minlength=len(secret_values))
            for detector in DETECTOR_FIELDS:
                result = rules[(detector, ATTEMPT_SCHEDULE, "reject")]
                mask = sweep.scoring._event_masks(data, result, schedules[ATTEMPT_SCHEDULE])["accepted"]
                replay_counts.append(pd.DataFrame({
                    "setting_id": setting.setting_id, "fit_trials": size, "mode": mode,
                    "detector": detector, "secret": secret_values, "trials": totals,
                    "accepted": np.bincount(secret[mask], minlength=len(secret_values)),
                }))
    replayed = pd.concat(replay_counts).set_index(index, verify_integrity=True).sort_index()
    larger_fit = replayed.index.get_level_values("fit_trials") == max(fits)
    larger_fit_counts = replayed.loc[larger_fit]
    pd.testing.assert_frame_equal(
        larger_fit_counts, archive.loc[larger_fit_counts.index], check_dtype=False,
    )
    observations = pd.concat([archive, replayed.loc[~larger_fit]])

    rows = []
    for (setting_id, size, mode, detector), cells in observations.groupby(level=keys):
        np.testing.assert_array_equal(cells.index.get_level_values("secret"), secret_values)
        accepted, totals = cells["accepted"].to_numpy(), cells["trials"].to_numpy()
        statistic, p_value, _, expected = chi2_contingency(
            [accepted, totals - accepted], correction=False,
        )
        rates = accepted / totals
        rows.append(dict(
            setting_id=setting_id, fit_trials=size, mode=mode, detector=detector,
            accepted=accepted.sum(), trials=totals.sum(),
            min_accepted=accepted.min(), max_accepted=accepted.max(),
            min_rate=rates.min(), max_rate=rates.max(), min_expected=expected.min(),
            cramers_v=np.sqrt(statistic / totals.sum()), p_value=p_value,
        ))
    comparisons = pd.DataFrame(rows)
    comparisons["holm_p_value"] = _holm_adjusted(comparisons["p_value"])
    return comparisons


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
    parser.add_argument("--summary", type=Path, default=SUMMARY,
                        help="Summary CSV covering the complete published proposal grid")
    parser.add_argument("--fit-trials", type=int, choices=[1_000, 10_000], default=10_000)
    parser.add_argument("--headline-calibration-csv", type=Path,
                        help="write the headline per-group rates and intervals to this file")
    parser.add_argument("--acceptance-by-secret", action="store_true",
                        help="test all four confirmations, replaying both proposal cutoff fits")
    args = parser.parse_args()
    if args.acceptance_by_secret:
        comparisons = acceptance_by_secret()
        print(f"Four combined confirmations, reject on alarm, {ATTEMPT_SCHEDULE}.")
        print(f"Both fits replayed for {ACCEPTANCE_SETTING}. The larger fit matches the archive.")
        print(f"Pearson 2×16 tests, Holm-adjusted across {len(comparisons)} comparisons.")
        print(comparisons.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
        return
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

    print("\nHeadline detector-table selection: " + ", ".join(f"{key}={value}" for key, value in TABLE_ONE_FILTER.items()))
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
