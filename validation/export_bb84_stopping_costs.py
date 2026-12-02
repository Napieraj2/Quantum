"""Regenerate the BB84 stopping-cost rows used by the report.

Run from the repository root with
``python validation/export_bb84_stopping_costs.py``.
Pass ``--output PATH`` to write the regenerated rows to a separate file.
"""

import argparse
from itertools import product
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_study.bb84 import bb84_config, run_cumulative, run_terminal


OUTPUT = ROOT / "results" / "bb84_stopping_costs.csv"
CONFIG = bb84_config("broad")


def _validate_report_grid(results):
    """Require one row for every condition in the report before writing."""
    keys = [
        "look_policy", "retained_checks", "look_counts",
        "is_attack", "intercept_fraction", "eve_p_z", "baseline_fit", "detector",
    ]
    schedules = (
        ("terminal", 20, "20"),
        ("terminal", 50, "50"),
        ("terminal", 100, "100"),
        ("cumulative", 20, "5|10|20"),
        ("cumulative", 50, "13|25|50"),
        ("cumulative", 100, "25|50|100"),
    )
    scenarios = (
        (False, 0.0, 0.5),
        (True, 0.025, 0.1),
        (True, 0.025, 0.5),
        (True, 0.025, 0.9),
    )
    detectors = ("Pooled QBER", "Basis U2", "State U4")
    expected = {
        (*schedule, *scenario, fit, detector)
        for schedule, scenario, fit, detector in product(schedules, scenarios, range(1, 5), detectors)
    }
    observed = set(results[keys].itertuples(index=False, name=None))
    missing = len(expected - observed)
    unexpected = len(observed - expected)
    duplicates = len(results) - len(observed)
    if missing or unexpected or duplicates:
        raise ValueError(
            "Invalid BB84 report grid "
            f"({missing} missing, {unexpected} unexpected, {duplicates} duplicate keys)"
        )


def _report_rows(frame, policy):
    rows = frame[
        frame["noise_profile"].eq("Erven reference")
        & frame["calibration_trials_per_state"].eq(10_000)
        & (
            (~frame["is_attack"] & frame["intercept_fraction"].eq(0))
            | (frame["is_attack"] & frame["intercept_fraction"].eq(0.025))
        )
    ].copy()
    rows["look_policy"] = policy
    if policy == "terminal":
        rows["look_counts"] = rows["retained_checks"].astype(str)
        rows["cutoff_trials"] = CONFIG.cutoff_trials
        rows["simulation_seed"] = CONFIG.terminal_seed
    else:
        rows["look_counts"] = rows["look_counts"].map(
            lambda looks: "|".join(map(str, looks))
        )
        rows["alarm_rate"] = rows["any_alarm_rate"]
        rows["cutoff"] = rows["maximum_cutoff"]
        rows["cutoff_trials"] = CONFIG.cumulative_cutoff_trials
        rows["simulation_seed"] = CONFIG.cumulative_seed
    rows["basis_match_probability"] = 0.5
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Path for the regenerated CSV")
    output = parser.parse_args(argv).output

    terminal = run_terminal(CONFIG)
    print("Completed final-decision sweep", flush=True)
    cumulative = run_cumulative(CONFIG)
    print("Completed scheduled-decision sweep", flush=True)
    results = pd.concat([
        _report_rows(terminal, "terminal"),
        _report_rows(cumulative, "cumulative"),
    ], ignore_index=True)
    _validate_report_grid(results)
    columns = [
        "look_policy", "look_counts", "noise_profile", "q_z", "q_x",
        "target_false_alarm", "retained_checks", "calibration_trials_per_state",
        "baseline_fit", "simulation_seed", "cutoff_trials",
        "basis_match_probability", "intercept_fraction", "eve_p_z", "is_attack",
        "detector", "alarm_count", "trials", "alarm_rate",
        "retained_checks_sum", "mean_retained_checks", "expected_transmitted_signals",
        "cutoff", "cutoff_tie_probability",
    ]
    policy_order = pd.Categorical(
        results["look_policy"], ("terminal", "cumulative"), ordered=True,
    )
    results = results.assign(_policy=policy_order).sort_values([
        "_policy", "retained_checks", "is_attack", "eve_p_z", "detector",
        "baseline_fit",
    ])
    results[columns].to_csv(output, index=False)
    print(f"Wrote {len(results):,} rows to {output}")


if __name__ == "__main__":
    main()
