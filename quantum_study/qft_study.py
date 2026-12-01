"""Paired QFT alarm and repeated-secret recovery study."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .qft_exchange import (
    _checks_per_attempt,
    _eve_biases,
    _validate_path_settings,
    simulate_paths,
)
from .qft_sweep_scoring import (
    DETECTORS,
    FIXED_LOOK_FRACTIONS,
    PREPARED_STATE_DETECTOR,
    TARGET_FALSE_ALARM,
    _percentage_looks,
    fit_alarm_rule,
    recovery_declarations,
    replay_alarm,
)


DEFAULT_SEED = 20261122


# The matched Z-basis controls in Gate_Baseline.ipynb supply these counts.
def load_gate_baseline(path):
    """Load the exported assignment probabilities and their provenance."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run Gate_Baseline.ipynb to create it.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("source") not in ("hardware", "aer"):
        raise ValueError(f"{path} must be a hardware or Aer export from Gate_Baseline.ipynb")
    rates = []
    for bit in (0, 1):
        shots = data.get(f"shots_{bit}")
        errors = data.get(f"errors_{bit}")
        if type(shots) is not int or type(errors) is not int or shots < 1 or not 0 <= errors <= shots:
            raise ValueError(f"{path} has invalid Z-control shot or error counts for bit {bit}")
        rates.append(errors / shots)
    return tuple(rates), data


# Proposal §2's cumulative schedule uses the checks collected so far.
def _check_totals(paths):
    errors = np.cumsum(np.asarray(paths["check_errors"]), axis=1)
    joint = np.cumsum(np.asarray(paths["joint_score"]), axis=1)
    return errors, joint


# The QFT notebook uses proposal §2's pooled error rate and check-pattern
# likelihoods. Its joint score sums the negative log likelihoods.
def _detector_statistics(paths, checks_per_attempt):
    errors, joint = _check_totals(paths)
    checks = checks_per_attempt * np.arange(1, errors.shape[1] + 1)
    pooled = errors / checks
    scores = dict(zip(DETECTORS, (pooled, joint)))
    if "prepared_state_score" in paths:
        scores[PREPARED_STATE_DETECTOR] = paths["prepared_state_score"].cumsum(axis=1)
    return scores


# Project plot metric from proposal §2's 16-key posterior. Select the marginal
# probability that Eve assigned to each bit Alice actually sent.
def _true_bit_probabilities(paths):
    secret = np.asarray(paths["secret"], dtype=int)
    secret_bits = (
        secret[:, None] >> np.arange(3, -1, -1)[None, :]
    ) & 1
    bit_one = np.asarray(paths["bit_posterior"], dtype=float)
    return np.where(secret_bits[:, None, :] == 1, bit_one, 1 - bit_one)


# Proposal §§2–3 ask for recovery before alarm, false alarms, and costs.
def _study_rows(
    paths, detector, alarm_attempt, false_alarm_attempt,
    declaration_attempt, declaration_guess, attempts, block_qubits,
):
    # Strictly before Bob's alarm is required by proposal §2, so Bob wins a tie.
    secret = np.asarray(paths["secret"], dtype=int)
    alarm_first = (
        (alarm_attempt <= attempts) & (alarm_attempt <= declaration_attempt)
    )
    declaration_first = (
        (declaration_attempt <= attempts) & (declaration_attempt < alarm_attempt)
    )
    correct = declaration_first & (declaration_guess == secret)
    incorrect = declaration_first & ~correct
    inconclusive = ~(alarm_first | declaration_first)
    # Count the costs requested in proposal §3 through Bob's alarm or the cap (§2).
    session_attempt = np.minimum(alarm_attempt, attempts)
    # All payload and check qubits traverse both legs.
    checks_per_attempt = _checks_per_attempt(block_qubits)
    transmitted_per_attempt = 2 * (4 + checks_per_attempt)

    # Project acceptance rule in QFT_Repeated_Secret.ipynb. Use Bob's alarms
    # through the final decision and require his decoded key to match Alice's.
    accepted = (alarm_attempt > attempts) & paths["final_key_agrees"]
    accepted_sessions = int(accepted.sum())
    exposed_accepted_keys = int((accepted & correct).sum())

    summary = {
        "block_qubits": block_qubits,
        "detector": detector,
        "trials": len(secret),
        "false_alarm_rate": np.mean(false_alarm_attempt <= attempts),
        "alarm_rate": np.mean(alarm_first),
        "correct_recovery_rate": np.mean(correct),
        "incorrect_recovery_rate": np.mean(incorrect),
        "inconclusive_rate": np.mean(inconclusive),
        "mean_checks": np.mean(checks_per_attempt * session_attempt),
        "mean_transmitted_qubits": np.mean(
            session_attempt * transmitted_per_attempt
        ),
        "accepted_sessions": accepted_sessions,
        "exposed_accepted_keys": exposed_accepted_keys,
        "accepted_key_exposure_rate": (
            exposed_accepted_keys / accepted_sessions if accepted_sessions else np.nan
        ),
    }
    return summary, alarm_first, correct, declaration_first


# Project plots for proposal §3's alarm and recovery results over time.
def _curve_rows(
    paths, detector, alarm_attempt, declaration_attempt,
    alarm_first, correct, declaration_first, attempts, block_qubits,
):
    true_bits = _true_bit_probabilities(paths)
    # A same-attempt alarm suppresses that attempt's posterior update. A
    # declaration uses its triggering posterior. All later values are frozen.
    last_available = np.full(len(alarm_attempt), attempts - 1, dtype=int)
    last_available[alarm_first] = alarm_attempt[alarm_first] - 2
    last_available[declaration_first] = (
        declaration_attempt[declaration_first] - 1
    )

    rows = []
    for attempt in range(1, attempts + 1):
        indices = np.minimum(attempt - 1, last_available)
        probabilities = np.full((len(indices), 4), 0.5)
        available = indices >= 0
        probabilities[available] = true_bits[
            np.flatnonzero(available), indices[available]
        ]
        rows.append({
            "attempt": attempt,
            "block_qubits": block_qubits,
            "detector": detector,
            "cumulative_alarm_rate": np.mean(
                alarm_first & (alarm_attempt <= attempt)
            ),
            "cumulative_correct_recovery_rate": np.mean(
                correct & (declaration_attempt <= attempt)
            ),
            **{
                f"bit_{bit + 1}": probabilities[:, bit].mean()
                for bit in range(4)
            },
        })
    return rows


def _path_rngs(seed_sequence):
    """Keep Bob's endpoint assignment draws out of the physical RNG stream."""
    endpoint_seed = seed_sequence.spawn(1)[0]
    return np.random.default_rng(seed_sequence), np.random.default_rng(endpoint_seed)


# Project validation for the QFT notebook's range of attempt caps and block settings.
def _validate_study(attempts, trials, block_qubits, intercept_probability):
    _validate_path_settings(trials, attempts, block_qubits, intercept_probability)
    if attempts < 4:
        raise ValueError("attempts must be an integer of at least four")


# Paired comparison for proposal §2. Default error rates come from Erven et al.
# (2009, §4). The notebook chooses the two Eve basis biases.
def run_qft_study(
    attempts=100,
    trials=256,
    block_qubits=2,
    intercept_probability=0.025,
    eve_z_probabilities=(0.1, 0.9),
    q_z=0.002,
    q_x=0.038,
    seed=DEFAULT_SEED,
    *,
    compare_prepared_state=False,
    readout_errors=(0.0, 0.0),
    target_false_alarm=TARGET_FALSE_ALARM,
):
    """Compare QFT detectors on shared trials.

    ``trials`` independent paths are used for each of three domains: fitting
    stationary-null alarm rules, measuring held-out false alarms, and the
    configured multi-Eve attack. Detector comparisons share every physical
    attack path. Looks occur at 25%, 50%, and 100% of the attempt cap; this is
    separate from the proposal's 20/50/100 retained-check factorial.
    Set ``compare_prepared_state`` to include the weighted marginal check errors.
    Use ``readout_errors`` for Bob's P(1|0) and P(0|1) assignment probabilities.
    ``target_false_alarm`` is the chance of at least one alarm across the
    configured looks in a noise-only trial; its default is the proposal's 5%.
    """
    _validate_study(attempts, trials, block_qubits, intercept_probability)
    eve_z_probabilities = _eve_biases(eve_z_probabilities)
    if not eve_z_probabilities:
        raise ValueError("eve_z_probabilities must contain at least one basis bias")

    # Proposal §2 calls for independent fitting and noise-only evaluation trials.
    looks = _percentage_looks(attempts, FIXED_LOOK_FRACTIONS)
    fit_root, null_root, attack_root, null_ties, attack_ties = (
        np.random.SeedSequence(seed).spawn(5)
    )
    common = dict(
        trials=trials,
        qubits=block_qubits,
        q_z=q_z,
        q_x=q_x,
        attempts=attempts,
        include_prepared_state=compare_prepared_state,
        readout_errors=readout_errors,
    )
    fit_rng, fit_endpoint_rng = _path_rngs(fit_root)
    null_rng, null_endpoint_rng = _path_rngs(null_root)
    attack_rng, attack_endpoint_rng = _path_rngs(attack_root)
    fitted_null = simulate_paths(
        fit_rng, endpoint_rng=fit_endpoint_rng, include_posterior=False, **common,
    )
    heldout_null = simulate_paths(
        null_rng, endpoint_rng=null_endpoint_rng, include_posterior=False, **common,
    )
    attack = simulate_paths(
        attack_rng,
        endpoint_rng=attack_endpoint_rng,
        intercept_probability=intercept_probability,
        eve_z_probabilities=eve_z_probabilities,
        **common,
    )

    # Use the same checks for both detectors, as in proposal §2's paired comparison.
    checks_per_attempt = _checks_per_attempt(block_qubits)
    fit_statistics = _detector_statistics(fitted_null, checks_per_attempt)
    null_statistics = _detector_statistics(heldout_null, checks_per_attempt)
    attack_statistics = _detector_statistics(attack, checks_per_attempt)
    rules = {
        detector: fit_alarm_rule(values, looks, target_false_alarm)
        for detector, values in fit_statistics.items()
    }
    null_draws = np.random.default_rng(null_ties).random((trials, 1))
    attack_draws = np.random.default_rng(attack_ties).random((trials, 1))
    false_alarms = {
        detector: replay_alarm(
            null_statistics[detector], looks, attempts, rule, null_draws,
        ).first_alarm
        for detector, rule in rules.items()
    }
    attack_alarms = {
        detector: replay_alarm(
            attack_statistics[detector], looks, attempts, rule, attack_draws,
        ).first_alarm
        for detector, rule in rules.items()
    }
    declaration_attempt, declaration_guess = recovery_declarations(attack["posterior"], attempts)

    # Package proposal §3 outcomes and project acceptance metrics for the notebook.
    summaries, curves = [], []
    for detector in rules:
        summary, alarm_first, correct, declaration_first = _study_rows(
            attack, detector, attack_alarms[detector], false_alarms[detector],
            declaration_attempt, declaration_guess, attempts, block_qubits,
        )
        summaries.append(summary)
        curves.extend(_curve_rows(
            attack, detector, attack_alarms[detector], declaration_attempt,
            alarm_first, correct, declaration_first, attempts, block_qubits,
        ))

    summary = pd.DataFrame(summaries)
    curve = pd.DataFrame(curves)
    summary["target_false_alarm"] = target_false_alarm
    curve["target_false_alarm"] = target_false_alarm
    return summary, curve
