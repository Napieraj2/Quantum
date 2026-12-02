#!/usr/bin/env python3
"""Estimate QFT transcript information within Bob's public outcomes.

The fixed Eve posterior is scored at the true key. Rejected sessions use the
posterior at Bob's first alarm, excluding later simulated disclosures.
Acceptance is the project's no-alarm plus oracle final-key-agreement event;
no separate confirmation-message leakage is simulated.
"""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quantum_study.qft_exchange import simulate_paired_paths  # noqa: E402
from quantum_study.qft_study import load_gate_baseline  # noqa: E402
from quantum_study.qft_sweep import (  # noqa: E402
    ATTACK_TRIALS, BASELINE, CONFIRMATION_SEED, EXTENSION_FITS,
    MAIN_SEED, MODES, _fit, _paths, _replay, _stable_seed,
)
from quantum_study.qft_sweep_grid import build_settings  # noqa: E402
from quantum_study import qft_sweep_scoring as scoring  # noqa: E402


SETTING_ID = "setting-1a1b7fb845dff582972f"
DETECTOR = scoring.POOLED_DETECTOR
SCHEDULE = "attempt_25_50_100"
POLICY = "reject"
FIT_TRIALS = EXTENSION_FITS[0]
TRIALS = 10 * ATTACK_TRIALS
BOOTSTRAP_REPS = 2_000
ANALYSIS_SEED = 20261208
OUTPUT = ROOT / "validation" / "results" / "qft_conditional_information.csv"


def _raw_attack_batch(setting, readout, purpose, seed):
    physical, ideal, hardware = _stable_seed(seed, setting.setting_id, purpose).spawn(3)
    return simulate_paired_paths(
        np.random.default_rng(physical),
        endpoint_modes=dict(zip(MODES, ((0.0, 0.0), readout))),
        endpoint_rngs=dict(zip(MODES, map(np.random.default_rng, (ideal, hardware)))),
        trials=ATTACK_TRIALS, qubits=setting.block_qubits,
        q_z=setting.q_z, q_x=setting.q_x, attempts=setting.attempts,
        intercept_probability=setting.intercept_probability,
        eve_z_probabilities=setting.eve_z_probabilities,
        redraw_probability=setting.redraw_probability,
        include_prepared_state=True, include_posterior=True,
        include_bit_posterior=False, balanced_secrets=True,
    )


def attack_paths(setting, readout):
    """Recreate the published combined cohort while retaining Eve's posterior path."""
    batches = []
    for batch in range(TRIALS // ATTACK_TRIALS):
        purpose = "attack" if batch == 0 else f"confirm-{batch - 1}"
        seed = MAIN_SEED if batch == 0 else CONFIRMATION_SEED
        batches.append(_raw_attack_batch(setting, readout, purpose, seed))
    posterior = np.concatenate([batch[MODES[0]]["posterior"] for batch in batches])
    declaration, guess = scoring.recovery_declarations(posterior, setting.attempts)
    combined = {}
    for mode in MODES:
        names = (name for name in batches[0][mode] if name != "posterior")
        combined[mode] = {
            name: np.concatenate([batch[mode][name] for batch in batches])
            for name in names
        }
        combined[mode].update(declaration=declaration, guess=guess)
    return combined, posterior


def calibration(setting, readout):
    name = setting.calibration_name
    fit = _paths(setting, name, f"fit-{FIT_TRIALS}", FIT_TRIALS, readout)
    return {FIT_TRIALS: _fit(setting, name, FIT_TRIALS, fit)}


def entropy_bits(values):
    counts = np.bincount(values, minlength=16)
    probabilities = counts[counts > 0] / len(values)
    return float(-(probabilities * np.log2(probabilities)).sum())


def _seed(label):
    digest = sha256(f"{ANALYSIS_SEED}/{label}".encode()).digest()[:8]
    return int.from_bytes(digest, "little")


def estimates(secret, true_probability, outcome, label):
    selected = np.flatnonzero(outcome)
    keys = secret[selected]
    log_score = np.log2(np.maximum(true_probability[selected], np.finfo(float).tiny))
    n = len(selected)
    if n == 0:
        raise RuntimeError(f"public outcome {label} has no observations")

    entropy = entropy_bits(keys)
    rng = np.random.default_rng(_seed(label))

    # Resample whole trials within each fixed secret stratum, then reselect the
    # outcome. This preserves the sweep's balanced-secret sampling design.
    strata = [np.flatnonzero(secret == value) for value in range(16)]
    bootstrap = np.empty((BOOTSTRAP_REPS, 2))
    for replicate in range(BOOTSTRAP_REPS):
        sample = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True) for indices in strata
        ])
        chosen = sample[outcome[sample]]
        sample_keys = secret[chosen]
        bootstrap[replicate] = (
            entropy_bits(sample_keys) + np.log2(
                np.maximum(true_probability[chosen], np.finfo(float).tiny)
            ).mean(),
            entropy_bits(sample_keys),
        )

    ba = entropy + log_score.mean()
    lower, upper = np.quantile(bootstrap, (0.025, 0.975), axis=0)
    return {
        "trials": n,
        "key_counts": json.dumps(np.bincount(keys, minlength=16).tolist(), separators=(",", ":")),
        "key_entropy_plugin_bits": entropy,
        "key_entropy_distribution_free_upper_bits": 4.0,
        "mean_log2_true_posterior": float(log_score.mean()),
        "barber_agakov_bits": ba,
        "barber_agakov_bootstrap_se": float(bootstrap[:, 0].std(ddof=1)),
        "barber_agakov_ci_low": float(lower[0]),
        "barber_agakov_ci_high": float(upper[0]),
        "key_entropy_bootstrap_ci_low": float(lower[1]),
        "key_entropy_bootstrap_ci_high": float(upper[1]),
    }


def main():
    setting = next(setting for setting in build_settings() if setting.setting_id == SETTING_ID)
    readout, _ = load_gate_baseline(BASELINE)
    plans = calibration(setting, readout)
    attack, posterior = attack_paths(setting, readout)
    _, replayed = _replay(setting, setting.setting_id, "attack", attack, plans)
    rule_key = (DETECTOR, SCHEDULE, POLICY)
    secret = attack[MODES[0]]["secret"]
    rows = []
    published = pd.read_csv(ROOT / "results" / "qft_readout_sweep" / "summary.csv.gz")
    for mode in MODES:
        decision = replayed[FIT_TRIALS][mode][rule_key]
        agrees = attack[mode]["final_key_agrees"]
        accepted = ~decision.rejected & agrees
        outcomes = {
            "accepted": accepted,
            "no_alarm_key_mismatch": ~decision.rejected & ~agrees,
            **{f"alarm_{look}": decision.rejected & (decision.first_alarm == look)
               for look in (25, 50, 100)},
        }
        category_counts = sum(mask.astype(int) for mask in outcomes.values())
        if np.any(category_counts != 1):
            raise RuntimeError("public outcome categories do not partition the trials")
        expected = published[
            published["setting_id"].eq(SETTING_ID)
            & published["cohort"].eq("combined")
            & published["mode"].eq(mode)
            & published["detector"].eq(DETECTOR)
            & published["schedule"].eq(SCHEDULE)
            & published["policy"].eq(POLICY)
            & published["fit_trials"].eq(FIT_TRIALS)
        ]
        if len(expected) != 1:
            raise RuntimeError("published confirmation row is not unique")
        expected = expected.iloc[0]
        counts_match = (
            accepted.sum() == expected["accepted"]
            and decision.rejected.sum() == expected["bob_alarm_first"]
        )
        if not counts_match:
            raise RuntimeError("recreated public outcomes differ from the published confirmation")

        stop = np.where(decision.rejected, decision.first_alarm, setting.attempts).astype(int)
        stopped_posterior = posterior[np.arange(TRIALS), stop - 1]
        true_probability = stopped_posterior[np.arange(TRIALS), secret]
        rule = plans[FIT_TRIALS][mode][DETECTOR, SCHEDULE]
        for outcome, mask in outcomes.items():
            rows.append({
                **setting.fields(),
                "mode": mode,
                "outcome": outcome,
                "public_stop_attempt": setting.attempts if not outcome.startswith("alarm_")
                                       else int(outcome.removeprefix("alarm_")),
                "detector": DETECTOR,
                "schedule": SCHEDULE,
                "policy": POLICY,
                "fit_trials": FIT_TRIALS,
                "attack_trials": TRIALS,
                "alarm_cutoff": rule.cutoff,
                "alarm_tie_probability": rule.tie_probability,
                "predictor": "fixed Eve posterior at public stop, scored at true key",
                "bootstrap_reps": BOOTSTRAP_REPS,
                "analysis_seed": ANALYSIS_SEED,
                **estimates(secret, true_probability, mask, f"{mode}/{outcome}"),
            })

    frame = pd.DataFrame(rows)
    for mode in MODES:
        selected = frame["mode"].eq(mode)
        conditional_entropy = np.average(
            frame.loc[selected, "key_entropy_plugin_bits"],
            weights=frame.loc[selected, "trials"],
        )
        frame.loc[selected, "public_outcome_plugin_mi_bits_descriptive"] = 4 - conditional_entropy
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(f"{OUTPUT.suffix}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(OUTPUT)
    print(frame[[
        "mode", "outcome", "trials", "key_entropy_plugin_bits",
        "barber_agakov_bits", "barber_agakov_ci_low", "barber_agakov_ci_high",
        "public_outcome_plugin_mi_bits_descriptive",
    ]].to_string(index=False))
    print(f"Wrote {len(frame)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
