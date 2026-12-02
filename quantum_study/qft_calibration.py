"""Focused QFT sensitivity to independently estimated link error rates.

The ideal-readout study reuses one physical fit, holdout, and attack sample
across known rates, point estimates, and the corners of their joint rate
confidence rectangle. These evaluations give sensitivity at selected rates.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .alarm_statistics import bernoulli_interval
from .qft_exchange import simulate_paired_paths
from .qft_sweep_grid import SweepSetting
from . import qft_sweep_scoring as scoring


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "validation/results/qft_finite_calibration.csv"
DEFAULT_SEED = 20261202
TRUE_RATES = (0.002, 0.038)
CALIBRATION_SIZES = (1_000, 10_000)
JOINT_INTERVAL_TAIL = 0.0125
DEFAULT_TRIALS = 4_096
SETTING = SweepSetting(
    study="proposal",
    noise_name="Erven reference",
    block_qubits=2,
    attempts=100,
    q_z=TRUE_RATES[0],
    q_x=TRUE_RATES[1],
    eve_z_probabilities=(0.1, 0.9),
    intercept_probability=0.025,
    redraw_probability=1.0,
)


def _rate_cases(rng):
    """Draw independent link calibration counts and return score-rate cases."""
    cases = {
        "known": {
            "calibration_trials_per_basis": 0,
            "q_z_errors": None,
            "q_x_errors": None,
            "rate_scenario": "known",
            "score_q_z": TRUE_RATES[0],
            "score_q_x": TRUE_RATES[1],
            "q_z_lower": TRUE_RATES[0],
            "q_z_upper": TRUE_RATES[0],
            "q_x_lower": TRUE_RATES[1],
            "q_x_upper": TRUE_RATES[1],
            "interval_tail_probability": None,
            "estimate_method": "known rates",
        }
    }
    for size in CALIBRATION_SIZES:
        errors = rng.binomial(size, TRUE_RATES)
        point = (errors + 0.5) / (size + 1)
        lower, upper = bernoulli_interval(
            errors, size, tail_probability=JOINT_INTERVAL_TAIL,
        )
        common = {
            "calibration_trials_per_basis": size,
            "q_z_errors": int(errors[0]),
            "q_x_errors": int(errors[1]),
            "q_z_lower": float(lower[0]),
            "q_z_upper": float(upper[0]),
            "q_x_lower": float(lower[1]),
            "q_x_upper": float(upper[1]),
            "interval_tail_probability": JOINT_INTERVAL_TAIL,
            "estimate_method": "Jeffreys point; Mannalath Eq. 60 bounds",
        }
        rates = {
            "point": point,
            "lower_lower": (lower[0], lower[1]),
            "lower_upper": (lower[0], upper[1]),
            "upper_lower": (upper[0], lower[1]),
            "upper_upper": (upper[0], upper[1]),
        }
        for scenario, pair in rates.items():
            cases[f"m{size}_{scenario}"] = {
                **common,
                "rate_scenario": scenario,
                "score_q_z": float(pair[0]),
                "score_q_x": float(pair[1]),
            }
    return cases


def _paths(seed, cases, trials, *, attack):
    children = seed.spawn(len(cases) + 1)
    names = tuple(cases)
    data = simulate_paired_paths(
        np.random.default_rng(children[0]),
        endpoint_modes={name: (0.0, 0.0) for name in names},
        endpoint_rngs={name: np.random.default_rng(child)
                       for name, child in zip(names, children[1:])},
        score_rates={name: (cases[name]["score_q_z"], cases[name]["score_q_x"])
                     for name in names},
        trials=trials,
        qubits=SETTING.block_qubits,
        q_z=SETTING.q_z,
        q_x=SETTING.q_x,
        attempts=SETTING.attempts,
        intercept_probability=SETTING.intercept_probability if attack else 0.0,
        eve_z_probabilities=SETTING.eve_z_probabilities if attack else (),
        redraw_probability=SETTING.redraw_probability if attack else 1.0,
        include_posterior=attack,
        include_bit_posterior=False,
        include_prepared_state=True,
        include_check_increments=True,
        balanced_secrets=attack,
    )
    declaration = guess = None
    if attack:
        declaration, guess = scoring.recovery_declarations(
            data[names[0]]["posterior"], SETTING.attempts,
        )
    for paths in data.values():
        paths["check_errors"] = paths.pop("check_error_increments")
        paths["joint_score"] = paths.pop("joint_score_increments")
        paths["prepared_state_score"] = paths.pop("prepared_state_score_increments")
        if attack:
            paths.pop("posterior")
            paths.update(declaration=declaration, guess=guess)
    return data


def _augment(rows, cases, rules, schedules, *, seed):
    records = []
    for row in rows:
        name = row.pop("mode")
        case = cases[name]
        schedule_key = next(
            key for key, schedule in schedules.items()
            if schedule.name == row["schedule"]
            and schedule.budget == row["retained_check_budget"]
        )
        rule = rules[name][row["detector"], schedule_key]
        schedule = schedules[schedule_key]
        record = {
            "seed": seed,
            "score_model": name,
            **case,
            "target_false_alarm": scoring.TARGET_FALSE_ALARM,
            "schedule_unit": schedule.unit,
            "look_count": schedule.looks.shape[1],
            "cutoff": rule.cutoff,
            "tie_probability": rule.tie_probability,
            **row,
        }
        record["false_alarm_rate"] = record["noise_alarm_count"] / record["noise_trials"]
        record["attack_alarm_rate"] = record["any_alarm_count"] / record["trials"]
        record["correct_recovery_rate"] = record["correct_recovery"] / record["trials"]
        records.append(record)
    frame = pd.DataFrame(records)
    keys = ["detector", "schedule", "retained_check_budget"]
    known = frame[frame.score_model == "known"].set_index(keys)
    for metric in ("false_alarm_rate", "attack_alarm_rate", "correct_recovery_rate"):
        reference = known[metric]
        frame[f"{metric}_difference_vs_known"] = [
            value - reference.loc[tuple(row[key] for key in keys)]
            for value, (_, row) in zip(frame[metric], frame.iterrows())
        ]
    return frame


def run_qft_calibration_sensitivity(
    *, trials=DEFAULT_TRIALS, seed=DEFAULT_SEED, output=DEFAULT_OUTPUT,
):
    """Write sensitivity of any-alarm rates and pre-alarm recovery rates."""
    if type(trials) is not int or trials < 16 or trials % 16:
        raise ValueError("trials must be a positive multiple of 16")
    roots = np.random.SeedSequence(seed).spawn(7)
    cases = _rate_cases(np.random.default_rng(roots[0]))
    schedules = scoring.make_schedule_catalog(SETTING, trials, roots[4])
    fit = _paths(roots[1], cases, trials, attack=False)
    rules = {
        name: scoring.fit_rules(paths, schedules)
        for name, paths in fit.items()
    }
    del fit

    noise_ties = scoring.make_tie_draws(trials, schedules, roots[5])
    holdout = _paths(roots[2], cases, trials, attack=False)
    noise_replays = {
        name: scoring.replay(
            paths, rules[name], schedules, noise_ties, collect_reset=False,
        )
        for name, paths in holdout.items()
    }
    del holdout

    rows = []
    attack_ties = scoring.make_tie_draws(trials, schedules, roots[6])
    attack = _paths(roots[3], cases, trials, attack=True)
    attack_replays = {
        name: scoring.replay(
            paths, rules[name], schedules, attack_ties, collect_reset=False,
        )
        for name, paths in attack.items()
    }
    for name, paths in attack.items():
        summary, _ = scoring.summarize_mode(
            SETTING, name, trials, schedules,
            noise_replays[name], paths, attack_replays[name],
        )
        rows.extend(summary)
    result = _augment(
        rows, cases, rules, schedules, seed=seed,
    ).sort_values([
        "calibration_trials_per_basis", "rate_scenario", "detector",
        "retained_check_budget", "schedule",
    ], kind="stable").reset_index(drop=True)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, float_format="%.12g")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    result = run_qft_calibration_sensitivity(
        trials=args.trials, seed=args.seed, output=args.output,
    )
    print(f"Wrote {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()
