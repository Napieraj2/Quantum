#!/usr/bin/env python3
"""Rerun two published QFT confirmation cells at alternate Eve thresholds."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantum_study.qft_exchange import RECOVERY_CONFIDENCE  # noqa: E402
from quantum_study.qft_study import load_gate_baseline  # noqa: E402
from quantum_study.qft_sweep import (  # noqa: E402
    ATTACK_TRIALS, BASELINE, CONFIRMATION_SEED, EXTENSION_FITS,
    HOLDOUT_TRIALS, MAIN_SEED, MODES, _fit, _paths, _replay, _score_attack,
)
from quantum_study.qft_sweep_grid import build_settings  # noqa: E402
from quantum_study import qft_sweep_scoring as scoring  # noqa: E402


THRESHOLDS = (0.95, 0.99, 0.999)
SETTING_IDS = (
    "setting-1a1b7fb845dff582972f",  # Two mixed-basis Eves, 100 attempts.
    "setting-8f214d10509822a5ad94",  # Sixteen X-only Eves, 200 attempts.
)
DETECTOR = scoring.POOLED_DETECTOR
SCHEDULE = "attempt_25_50_100"
POLICY = "reject"
FIT_TRIALS = EXTENSION_FITS[0]
OUTPUT = ROOT / "validation" / "results" / "qft_confidence_sensitivity.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--attack-trials", type=int, default=10_240)
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    return parser.parse_args()


def attack_paths(setting, readout, confidence, trials):
    """Recreate the published screen or combined confirmation seed layout."""
    if trials not in (ATTACK_TRIALS, 10 * ATTACK_TRIALS):
        raise ValueError("attack trials must be 1,024 (screen) or 10,240 (combined)")
    batches = []
    for batch in range(trials // ATTACK_TRIALS):
        purpose = "attack" if batch == 0 else f"confirm-{batch - 1}"
        seed = MAIN_SEED if batch == 0 else CONFIRMATION_SEED
        batches.append(_paths(
            setting, setting.setting_id, purpose, ATTACK_TRIALS, readout,
            attack=True, seed=seed, recovery_confidence=confidence,
        ))
    return {
        mode: {name: np.concatenate([batch[mode][name] for batch in batches])
               for name in batches[0][mode]}
        for mode in MODES
    }


def calibration(setting, readout):
    """Recreate one saved null fit and holdout, independent of Eve's threshold."""
    name = setting.calibration_name
    fit_paths = _paths(setting, name, f"fit-{FIT_TRIALS}", FIT_TRIALS, readout)
    plans = {FIT_TRIALS: _fit(setting, name, FIT_TRIALS, fit_paths)}
    holdout_paths = _paths(setting, name, "holdout", HOLDOUT_TRIALS, readout)
    _, holdout = _replay(setting, name, "holdout", holdout_paths, plans)
    return plans, holdout


def result_rows(setting, confidence, attack, plans, holdout):
    summary = pd.DataFrame(_score_attack(setting, attack, plans, holdout)["summary"])
    selected = summary[
        summary["detector"].eq(DETECTOR)
        & summary["schedule"].eq(SCHEDULE)
        & summary["policy"].eq(POLICY)
        & summary["fit_trials"].eq(FIT_TRIALS)
    ].set_index("mode")
    if list(selected.index) != list(MODES):
        raise RuntimeError("sensitivity projection did not produce one row per readout mode")

    shared = attack[MODES[0]]
    declared = shared["declaration"] <= setting.attempts
    correct_guess = shared["guess"] == shared["secret"]
    declarations = {
        "declaration_count": int(np.count_nonzero(declared)),
        "correct_declaration_count": int(np.count_nonzero(declared & correct_guess)),
        "wrong_declaration_count": int(np.count_nonzero(declared & ~correct_guess)),
    }
    rows = []
    for mode in MODES:
        source = selected.loc[mode]
        rule = plans[FIT_TRIALS][mode][DETECTOR, SCHEDULE]
        rows.append({
            **setting.fields(),
            "recovery_confidence": confidence,
            "mode": mode,
            "detector": DETECTOR,
            "schedule": SCHEDULE,
            "policy": POLICY,
            "fit_trials": FIT_TRIALS,
            "noise_trials": int(source["noise_trials"]),
            "attack_trials": int(source["trials"]),
            "alarm_cutoff": rule.cutoff,
            "alarm_tie_probability": rule.tie_probability,
            "alarm_centers_sha256": sha256(rule.centers.tobytes()).hexdigest(),
            "alarm_scales_sha256": sha256(rule.scales.tobytes()).hexdigest(),
            "noise_alarm_count": int(source["noise_alarm_count"]),
            "noise_reject_count": int(source["noise_reject_count"]),
            **declarations,
            "bob_alarm_first": int(source["bob_alarm_first"]),
            "any_alarm_count": int(source["any_alarm_count"]),
            "correct_before_alarm": int(source["correct_recovery"]),
            "wrong_before_alarm": int(source["incorrect_recovery"]),
            "reached_cap": int(source["reached_cap"]),
            "accepted": int(source["accepted"]),
            "exposed": int(source["exposed"]),
            "final_key_agreement_count": int(source["final_key_agreement_count"]),
            "mean_checks": float(source["mean_checks"]),
            "mean_qubit_transmissions": float(source["mean_qubit_transmissions"]),
        })
    return rows


def verify_published_default(rows, trials):
    """Require the explicit 0.99 rerun to reproduce the saved count rows."""
    cohort = "screen" if trials == ATTACK_TRIALS else "combined"
    published = pd.read_csv(ROOT / "results" / "qft_readout_sweep" / "summary.csv.gz")
    mapping = {
        "correct_before_alarm": "correct_recovery",
        "wrong_before_alarm": "incorrect_recovery",
    }
    fields = (
        "noise_alarm_count", "noise_reject_count", "bob_alarm_first", "any_alarm_count",
        "correct_before_alarm", "wrong_before_alarm", "reached_cap", "accepted", "exposed",
        "final_key_agreement_count",
    )
    checked = 0
    for row in rows:
        if row["recovery_confidence"] != RECOVERY_CONFIDENCE:
            continue
        expected = published[
            published["setting_id"].eq(row["setting_id"])
            & published["cohort"].eq(cohort)
            & published["mode"].eq(row["mode"])
            & published["detector"].eq(DETECTOR)
            & published["schedule"].eq(SCHEDULE)
            & published["policy"].eq(POLICY)
            & published["fit_trials"].eq(FIT_TRIALS)
        ]
        if len(expected) != 1:
            raise RuntimeError("published default projection is not unique")
        expected = expected.iloc[0]
        if any(row[field] != int(expected[mapping.get(field, field)]) for field in fields):
            raise RuntimeError(f"0.99 rerun differs from published row for {row['setting_id']}")
        checked += 1
    if checked != len(SETTING_IDS) * len(MODES):
        raise RuntimeError("thresholds must include the published 0.99 default")


def main():
    args = parse_args()
    thresholds = tuple(args.thresholds)
    if RECOVERY_CONFIDENCE not in thresholds:
        raise SystemExit("thresholds must include 0.99 for the published-result check")
    if any(not np.isfinite(value) or not 0 < value < 1 for value in thresholds):
        raise SystemExit("thresholds must be finite probabilities strictly between zero and one")
    if args.attack_trials not in (ATTACK_TRIALS, 10 * ATTACK_TRIALS):
        raise SystemExit("attack trials must be 1,024 (screen) or 10,240 (combined)")
    custom = args.attack_trials != 10_240 or thresholds != THRESHOLDS
    if custom and args.output.resolve() == OUTPUT.resolve():
        raise SystemExit("custom or smoke runs require a distinct explicit --output")
    settings = {setting.setting_id: setting for setting in build_settings()}
    selected = [settings[setting_id] for setting_id in SETTING_IDS]
    if not all(setting.confirmation for setting in selected):
        raise RuntimeError("sensitivity settings must remain prespecified confirmations")
    readout, _ = load_gate_baseline(BASELINE)
    rows = []
    start = monotonic()
    for setting in selected:
        print(f"Calibrating {setting.setting_id}", flush=True)
        plans, holdout = calibration(setting, readout)
        for confidence in thresholds:
            section = monotonic()
            print(f"Rerunning {setting.setting_id} at {confidence:g}", flush=True)
            attack = attack_paths(setting, readout, confidence, args.attack_trials)
            rows.extend(result_rows(setting, confidence, attack, plans, holdout))
            print(f"  finished in {monotonic() - section:.1f}s", flush=True)
    verify_published_default(rows, args.attack_trials)
    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f"{args.output.suffix}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(args.output)
    print(f"Wrote {len(frame)} rows to {args.output} in {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
