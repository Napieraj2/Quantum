"""Demonstrate QFT alarm behavior under time-correlated channel drift.

This is future work rather than part of the repeated-secret proposal test.
It compares a fixed null center with a post-decision EWMA update.  Run a
text-only demonstration from the repository root with::

    python -m future_work.qft_channel_drift

The QFT circuit follows Papadopoulos and Linvill, §4.1. Both policies use
the same decision times and are fitted on stationary noise. The averaged
intercept-resend channel supplies Bob's scores for the alarm comparison.
https://arxiv.org/abs/2404.12507v2
"""

import argparse
from collections.abc import Mapping

import numpy as np
import pandas as pd

from quantum_study.qft_exchange import _bits, _null_decoding_probabilities, _rotations
from quantum_study.qft_sweep_scoring import TARGET_FALSE_ALARM, fit_alarm_rule, replay_alarm


ATTEMPT_CAP, LOOK_EVERY, DEFAULT_SEED = 500, 5, 20261122
REFERENCE_NOISE = (0.002, 0.038)
INTERCEPT_PROBABILITY = 0.025
EVE_Z_PROBABILITIES = (0.1, 0.9)


def _paths(values, name, attempts=None):
    paths = np.asarray(values, dtype=float)
    if paths.ndim != 2 or not paths.shape[0]:
        raise ValueError(f"{name} must be a nonempty two-dimensional array")
    if attempts is not None and paths.shape[1] != attempts:
        raise ValueError(f"{name} must have {attempts} attempt columns")
    if not np.isfinite(paths).all():
        raise ValueError(f"{name} must contain only finite values")
    return paths


def _window_scores(paths, look_every):
    return paths.reshape(len(paths), -1, look_every).sum(axis=2)


def _cumulative_residuals(window_scores, initial_center, update_weight):
    """Score a window before using it to update the next window's center."""
    center = np.full(len(window_scores), initial_center, dtype=float)
    cumulative = np.zeros(len(window_scores), dtype=float)
    residuals = np.empty_like(window_scores, dtype=float)
    for look, observed in enumerate(window_scores.T):
        difference = observed - center
        cumulative += difference
        residuals[:, look] = cumulative
        center += update_weight * difference
    return residuals


def _compose_pauli_channels(channels):
    """Collapse sequential local channels for equatorial product states."""
    direct, conjugate = 1.0, 0.0
    for q_z, q_x in channels:
        scale = 1 - q_z - 2 * q_x
        direct, conjugate = (
            scale * direct + q_z * conjugate,
            scale * conjugate + q_z * direct,
        )
    return conjugate, (1 - direct - conjugate) / 2


def compare_alarm_policies(
    calibration, cases, *, look_every=LOOK_EVERY, update_weight=0.5,
    target=TARGET_FALSE_ALARM, seed=DEFAULT_SEED,
):
    """Compare fixed and adaptive centers on shared surprise-score paths."""
    calibration = _paths(calibration, "calibration")
    if type(look_every) is not int or look_every < 1:
        raise ValueError("look_every must be a positive integer")
    attempts = calibration.shape[1]
    if not attempts or attempts % look_every:
        raise ValueError("attempts must be a positive multiple of look_every")
    if not 0 <= update_weight <= 1:
        raise ValueError("update_weight must be between zero and one")
    if not isinstance(cases, Mapping) or not cases:
        raise ValueError("cases must be a nonempty mapping of names to arrays")

    look_attempts = np.arange(look_every, attempts + 1, look_every, dtype=int)
    look_indices = np.arange(1, len(look_attempts) + 1, dtype=int)
    null_windows = _window_scores(calibration, look_every)
    initial_center = float(null_windows.mean())
    policy_weights = {"Fixed": 0.0, "Adaptive center": update_weight}
    rules = {
        policy: fit_alarm_rule(
            _cumulative_residuals(null_windows, initial_center, weight),
            look_indices,
            target,
        )
        for policy, weight in policy_weights.items()
    }

    rng = np.random.default_rng(seed)
    summary_rows, curve_rows = [], []
    for condition, values in cases.items():
        if not isinstance(condition, str) or not condition:
            raise ValueError("case names must be nonempty strings")
        windows = _window_scores(
            _paths(values, f"cases[{condition!r}]", attempts), look_every,
        )
        tie_draws = rng.random((len(windows), 1))
        condition_rows, final_alarms = [], {}

        for policy, weight in policy_weights.items():
            residuals = _cumulative_residuals(windows, initial_center, weight)
            decision = replay_alarm(
                residuals, look_indices, len(look_indices), rules[policy], tie_draws,
            )
            final_alarms[policy] = decision.rejected
            alarm_count = int(decision.rejected.sum())
            condition_rows.append({
                "condition": condition,
                "policy": policy,
                "alarm_count": alarm_count,
                "trials": len(windows),
                "rate": alarm_count / len(windows),
                "fixed_only": 0,
            })
            curve_rows.extend(
                {
                    "condition": condition,
                    "policy": policy,
                    "attempt": int(attempt),
                    "fraction_alarmed": float(np.mean(decision.first_alarm <= look)),
                }
                for attempt, look in zip(look_attempts, look_indices)
            )

        condition_rows[1]["fixed_only"] = int(np.sum(
            final_alarms["Fixed"] & ~final_alarms["Adaptive center"]
        ))
        summary_rows.extend(condition_rows)

    return pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def _sample_check_scores(rng, trials, noise_by_attempt, reference_noise, eve_channels=()):
    """Score four two-qubit hidden checks per attempt on Bob's exact null."""
    noise_by_attempt = np.asarray(noise_by_attempt, dtype=float)
    attempts = len(noise_by_attempt)
    if noise_by_attempt.shape not in ((attempts, 2), (attempts, trials, 2)):
        raise ValueError("noise_by_attempt must have shape (attempts, 2) or (attempts, trials, 2)")
    if (
        not np.isfinite(noise_by_attempt).all()
        or np.any(noise_by_attempt < 0)
        or np.any(noise_by_attempt.sum(axis=-1) > 1)
    ):
        raise ValueError("channel probabilities must be finite, nonnegative, and sum to at most one")

    qubits, blocks = 2, 4
    rotations = _rotations(qubits)
    block_bits = _bits(qubits)
    shape = (trials, blocks)
    secret = rng.integers(0, 2, size=shape)
    scores = np.empty((trials, attempts))
    for attempt, noise in enumerate(noise_by_attempt):
        check_position = rng.integers(0, 2, size=shape)
        check_value = rng.integers(0, 2, size=shape)
        check_shift = 1 - check_position
        check_only = check_value << check_shift
        phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(*shape, qubits)))
        matching = (
            block_bits[:, check_position].transpose(1, 2, 0)
            == check_value[..., None]
        )

        q_z, q_x = noise.T
        if noise.ndim == 2:
            q_z, q_x = q_z[:, None], q_x[:, None]
        effective = _compose_pauli_channels(((q_z, q_x), *eve_channels))
        actual_message = check_only + (secret << check_position)
        physical = _null_decoding_probabilities(
            phases, actual_message[..., None], rotations, *effective,
        )
        chance_of_match = (physical * matching).sum(axis=-1)
        matched = rng.random(shape) < chance_of_match

        # Condition on Bob's phases and the disclosed check while averaging
        # the attack-free model over the two unknown payload values.
        candidates = np.stack(
            (check_only, check_only + (1 << check_position)), axis=-1,
        )
        nominal = _null_decoding_probabilities(
            phases, candidates, rotations, *reference_noise,
        )
        likelihood = (
            nominal * (matching == matched[..., None])
        ).sum(axis=-1)
        scores[:, attempt] = -np.log(
            np.maximum(likelihood, np.finfo(float).tiny)
        ).sum(axis=-1)
    return scores


def _sample_noise_multipliers(rng, attempts, trials):
    """Draw bounded, per-trial mean-reverting noise from a separate stream."""
    persistence = 0.98
    innovation_sd = 0.30 * np.sqrt(1 - persistence**2)
    levels = np.ones((attempts, trials))
    for attempt in range(1, attempts):
        previous_offset = levels[attempt - 1] - 1
        jitter = rng.normal(0, innovation_sd, size=trials)
        levels[attempt] = np.clip(
            1 + persistence * previous_offset + jitter, 0.5, 2.0,
        )
    return levels


def run_qft_channel_drift_demo(
    trials=512, seed=DEFAULT_SEED, *, calibration_trials=2048,
    attempt_cap=ATTEMPT_CAP, look_every=LOOK_EVERY, update_weight=0.5,
    target=TARGET_FALSE_ALARM,
):
    """Return summary and alarm curves for the four historical conditions."""
    if type(look_every) is not int or look_every < 1:
        raise ValueError("look_every must be a positive integer")
    if type(attempt_cap) is not int or attempt_cap < look_every or attempt_cap % look_every:
        raise ValueError("attempt_cap must be a positive multiple of look_every")
    if type(trials) is not int or type(calibration_trials) is not int:
        raise ValueError("trial counts must be integers")
    if trials < 1 or calibration_trials < 1:
        raise ValueError("trial counts must be positive")
    if not 0 <= update_weight <= 1:
        raise ValueError("update_weight must be between zero and one")
    if not np.isscalar(target) or not 0 < target < 1:
        raise ValueError("target must be between zero and one")

    stable = np.tile(REFERENCE_NOISE, (attempt_cap, 1))
    noise_seed, trials_seed = np.random.SeedSequence(seed).spawn(2)
    levels = _sample_noise_multipliers(
        np.random.default_rng(noise_seed), attempt_cap, trials,
    )
    drift = levels[..., None] * np.asarray(REFERENCE_NOISE)

    # Averaging an unobserved basis-B intercept-resend measurement gives
    # (rho + B rho B) / 2. Compose each Eve's local channel on each leg.
    eve_channels = tuple(
        (
            INTERCEPT_PROBABILITY * (1 - p_z) / 2,
            INTERCEPT_PROBABILITY * p_z / 2,
        )
        for p_z in EVE_Z_PROBABILITIES
    )
    settings = {
        "Stable noise": (stable, ()),
        "Drifting noise": (drift, ()),
        "Interception": (stable, eve_channels),
        "Drift and interception": (drift, eve_channels),
    }
    streams = trials_seed.spawn(len(settings) + 2)
    calibration = _sample_check_scores(
        np.random.default_rng(streams[0]), calibration_trials, stable,
        REFERENCE_NOISE,
    )
    cases = {
        condition: _sample_check_scores(
            np.random.default_rng(stream), trials, noise, REFERENCE_NOISE, eves,
        )
        for (condition, (noise, eves)), stream in zip(settings.items(), streams[1:-1])
    }
    return compare_alarm_policies(
        calibration,
        cases,
        look_every=look_every,
        update_weight=update_weight,
        target=target,
        seed=streams[-1],
    )


def plot_alarm_curves(curves):
    """Return a compact figure of the cumulative alarm curves."""
    import matplotlib.pyplot as plt

    conditions = curves["condition"].drop_duplicates().tolist()
    if not conditions:
        raise ValueError("curves must contain at least one condition")
    columns = min(2, len(conditions))
    rows = (len(conditions) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, sharex=True, sharey=True, squeeze=False,
        figsize=(4.5 * columns, 3 * rows), layout="constrained",
    )
    for axis, condition in zip(axes.flat, conditions):
        selected = curves[curves["condition"] == condition]
        for policy, path in selected.groupby("policy", sort=False):
            axis.plot(path["attempt"], path["fraction_alarmed"], label=policy)
        axis.set(title=condition, xlabel="Attempt", ylabel="Fraction alarmed", ylim=(0, 1))
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(conditions):]:
        axis.remove()
    axes.flat[0].legend()
    return fig


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--calibration-trials", type=int, default=2048)
    parser.add_argument("--attempt-cap", type=int, default=ATTEMPT_CAP)
    parser.add_argument("--look-every", type=int, default=LOOK_EVERY)
    parser.add_argument("--update-weight", type=float, default=0.5)
    parser.add_argument("--target", type=float, default=TARGET_FALSE_ALARM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--plot", action="store_true", help="Display cumulative alarm curves")
    options = vars(parser.parse_args())
    show_plot = options.pop("plot")
    summary, curves = run_qft_channel_drift_demo(**options)
    display = summary.copy()
    display["rate"] = display["rate"].map("{:.1%}".format)
    print(display.to_string(index=False))
    print(f"\nReturned {len(curves):,} cumulative alarm-curve rows; no files were written.")
    if show_plot:
        import matplotlib.pyplot as plt

        plot_alarm_curves(curves)
        plt.show()


if __name__ == "__main__":
    _main()
