"""Compare out-of-proposal alarm schedules and responses for uniform-bias Eves.

The random schedule varies when and how often Bob can alarm. The false-alarm
target is for at least one alarm in a noise-only trial. The reset policy can
dismiss alarms before the final attempt.
"""

import numpy as np
import pandas as pd

from .qft_exchange import _eve_biases, simulate_paths
from .qft_study import (
    DEFAULT_SEED,
    _check_totals,
    _path_rngs,
    _validate_study,
)
from .qft_sweep_scoring import (
    DETECTORS,
    FIXED_LOOK_FRACTIONS,
    TARGET_FALSE_ALARM,
    _percentage_looks,
    fit_alarm_rule,
    recovery_declarations,
    replay_alarm,
)


# Project follow-up in README.md#qft-alarm-response-results. Reuse the fixed
# schedule and randomly choose the number and timing of earlier decisions.
def _look_schedules(rng, trials, attempts, look_range):
    fewest, most = look_range
    fixed = _percentage_looks(attempts, FIXED_LOOK_FRACTIONS)
    # Pad shorter schedules with the final look. Replay only evaluates it once.
    random = np.full((trials, most), attempts)
    for row, count in zip(random, rng.integers(fewest, most + 1, trials)):
        row[:count - 1] = np.sort(rng.choice(attempts - 1, count - 1, replace=False) + 1)
    return {"Percentage": np.broadcast_to(fixed, (trials, len(fixed))), "Random": random}


# Project follow-up comparing alarm schedules and responses for uniform-bias Eves.
# See README.md#qft-alarm-response-results for the saved settings and results.
def run_qft_alarm_comparison(
    *, attempts=100, trials=1024, block_qubits=2, intercept_probability=0.025,
    coalition_sizes=(1, 2, 4, 8, 16), random_look_range=(2, 4),
    q_z=0.002, q_x=0.038, seed=DEFAULT_SEED, readout_errors=(0.0, 0.0),
    target_false_alarm=TARGET_FALSE_ALARM, eve_p_z=0.0,
):
    """Compare alarms and final key acceptance for equal-bias coalitions.

    ``exposed_after_reset`` counts exposed keys that Bob accepted in trials
    where he reset. Eve may have recovered the key before or after that reset.
    ``target_false_alarm`` applies across all looks in one noise-only trial.
    Every Eve chooses Z with probability ``eve_p_z``; the default is X-only.
    """
    _validate_study(attempts, trials, block_qubits, intercept_probability)
    coalition_sizes = tuple(coalition_sizes)
    if not coalition_sizes or any(type(size) is not int or size < 1 for size in coalition_sizes):
        raise ValueError("coalition_sizes must contain positive integers")
    fewest, most = random_look_range
    if type(fewest) is not int or type(most) is not int or not 2 <= fewest <= most <= attempts:
        raise ValueError("random_look_range must be within [2, attempts]")
    eve_p_z = _eve_biases((eve_p_z,))[0]

    # Proposal §2 separates fitting, noise-only evaluation, and attack samples.
    fit_seed, noise_seed, attack_seed, schedule_seed, tie_seed = np.random.SeedSequence(seed).spawn(5)
    schedule_rng = np.random.default_rng(schedule_seed)
    fit_looks, noise_looks, attack_looks = (
        _look_schedules(schedule_rng, trials, attempts, random_look_range) for _ in range(3)
    )
    # Reuse a tie draw until the score resets, then draw independently for the fresh window.
    tie_width = max(
        looks.shape[1]
        for schedules in (noise_looks, attack_looks)
        for looks in schedules.values()
    )
    noise_ties, attack_ties = np.random.default_rng(tie_seed).random(
        (2, trials, tie_width)
    )
    common = dict(
        trials=trials, attempts=attempts, qubits=block_qubits,
        q_z=q_z, q_x=q_x, readout_errors=readout_errors,
    )
    fit_rng, fit_endpoint_rng = _path_rngs(fit_seed)
    noise_rng, noise_endpoint_rng = _path_rngs(noise_seed)
    fit_totals = _check_totals(simulate_paths(
        fit_rng, endpoint_rng=fit_endpoint_rng, include_posterior=False, **common,
    ))
    rules = {
        (detector, schedule): fit_alarm_rule(totals, looks, target_false_alarm)
        for detector, totals in zip(DETECTORS, fit_totals)
        for schedule, looks in fit_looks.items()
    }
    del fit_totals
    noise_totals = _check_totals(simulate_paths(
        noise_rng, endpoint_rng=noise_endpoint_rng, include_posterior=False, **common,
    ))
    noise_rates = {}
    for detector, totals in zip(DETECTORS, noise_totals):
        for schedule, looks in noise_looks.items():
            key = (detector, schedule)
            decision = replay_alarm(
                totals, looks, attempts, rules[key], noise_ties,
                reset=True, tie_at_reset_look=True,
            )
            noise_rates[key] = np.mean(decision.first_alarm <= attempts), decision.rejected.mean()
    del noise_totals, totals

    # Reuse each attack path across both detectors, schedules, and alarm responses.
    results = []
    for eve_count, path_seed in zip(coalition_sizes, attack_seed.spawn(len(coalition_sizes))):
        path_rng, endpoint_rng = _path_rngs(path_seed)
        paths = simulate_paths(
            path_rng, endpoint_rng=endpoint_rng,
            intercept_probability=intercept_probability,
            eve_z_probabilities=(eve_p_z,) * eve_count, **common,
        )
        declared_at, guess = recovery_declarations(paths["posterior"], attempts)
        recovered = (declared_at <= attempts) & (guess == paths["secret"])
        key_agrees = paths["final_key_agrees"]
        attack_totals = _check_totals(paths)
        del paths

        for detector, totals in zip(DETECTORS, attack_totals):
            for schedule, looks in attack_looks.items():
                key = (detector, schedule)
                decision = replay_alarm(
                    totals, looks, attempts, rules[key], attack_ties,
                    reset=True, tie_at_reset_look=True,
                )
                first = decision.first_alarm
                crossed = first <= attempts
                noise_crossing, noise_final = noise_rates[key]
                settings = {
                    "eve_count": eve_count,
                    "eve_p_z": eve_p_z,
                    "target_false_alarm": target_false_alarm,
                    # Proposal §2 assumes independent interception. This is the
                    # chance that at least one Eve hits a qubit on a given leg.
                    "effective_intercept_probability": 1 - (1 - intercept_probability) ** eve_count,
                    "schedule": schedule,
                    "detector": detector,
                    "trials": trials,
                    "noise_crossing_rate": noise_crossing,
                    "attack_crossing_rate": crossed.mean(),
                    "recovered_before_first_crossing": int((recovered & (declared_at < first)).sum()),
                }
                # Project key-acceptance rules in validation/MODEL_NOTES.md#glossary.
                # Both responses require Bob's final key to match Alice's.
                for policy, rejected, noise_rejected, reset_sessions in (
                    ("Reject on alarm", crossed, noise_crossing, False),
                    ("Reset on interim alarm", decision.rejected, noise_final, decision.reset),
                ):
                    accepted = ~rejected & key_agrees
                    exposed = accepted & recovered
                    accepted_count = int(accepted.sum())
                    exposed_count = int(exposed.sum())
                    results.append({
                        **settings,
                        "alarm_policy": policy,
                        "noise_reject_rate": noise_rejected,
                        "sessions_reset": int(np.count_nonzero(reset_sessions)),
                        "accepted_sessions": accepted_count,
                        "exposed_accepted_keys": exposed_count,
                        "exposed_after_reset": int((exposed & reset_sessions).sum()),
                        "accepted_key_exposure_rate": (
                            exposed_count / accepted_count if accepted_count else np.nan
                        ),
                    })
    return pd.DataFrame(results)
