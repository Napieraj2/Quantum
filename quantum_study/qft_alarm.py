"""Compare out-of-proposal alarm schedules and responses for uniform-bias Eves.

The random schedule varies when and how often Bob can alarm. Its noise-only
false-alarm target averages over the sampled schedules. The reset policy can
dismiss alarms before the final attempt.
"""

import numpy as np
import pandas as pd

from .qft_exchange import _eve_biases, simulate_paths
from .qft_study import (
    DEFAULT_SEED,
    _detector_statistics,
    _path_rngs,
    _validate_study,
)
from .qft_sweep_grid import percentage_looks, random_looks
from .qft_sweep_scoring import (
    TARGET_FALSE_ALARM,
    fit_alarm_rule,
    recovery_declarations,
    replay_alarm,
)


# Project follow-up in README.md#qft-alarm-response-results. Reuse the fixed
# schedule and randomly choose the number and timing of earlier decisions.
def _look_schedules(rng, trials, attempts, look_range):
    fixed = percentage_looks(attempts)
    return {
        "Percentage": np.broadcast_to(fixed, (trials, len(fixed))),
        "Random": random_looks(rng, trials, attempts, look_range),
    }


def _decisions(check_totals, schedules, rules, attempts, ties):
    for detector, totals in check_totals.items():
        for schedule, looks in schedules.items():
            key = (detector, schedule)
            yield key, replay_alarm(
                totals, looks, attempts, rules[key], ties,
                reset=True, tie_at_reset_look=True,
            )


# Project follow-up comparing alarm schedules and responses for uniform-bias Eves.
# See README.md#earlier-qft-studies for the saved follow-up results.
def run_qft_alarm_comparison(
    *, attempts=100, trials=1024, block_qubits=2, intercept_probability=0.025,
    coalition_sizes=(1, 2, 4, 8, 16), random_look_range=(2, 4),
    q_z=0.002, q_x=0.038, seed=DEFAULT_SEED, readout_errors=(0.0, 0.0),
    target_false_alarm=TARGET_FALSE_ALARM, eve_p_z=0.0,
):
    """Compare alarms and final key acceptance for equal-bias coalitions.

    ``exposed_after_reset`` counts exposed keys that Bob accepted in trials
    where he reset. Eve may have recovered the key before or after that reset.
    ``noise_reject_rate`` measures rejections due to alarms. Final key
    disagreement is a separate acceptance criterion. The nominal effective
    intercept probability is per qubit, per leg, while Eve is active.
    Keep ``coalition_sizes`` in the same order to reproduce seeded results.
    Every Eve chooses Z with probability ``eve_p_z``; the default is X-only.
    """
    _validate_study(attempts, trials, block_qubits, intercept_probability)
    coalition_sizes = tuple(coalition_sizes)
    if not coalition_sizes or any(type(size) is not int or size < 1 for size in coalition_sizes):
        raise ValueError("coalition_sizes must contain positive integers")
    if len(set(coalition_sizes)) != len(coalition_sizes):
        raise ValueError("coalition_sizes must be unique")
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
    tie_width = max(looks.shape[1] for looks in fit_looks.values())
    noise_ties, attack_ties = np.random.default_rng(tie_seed).random(
        (2, trials, tie_width)
    )
    common = dict(
        trials=trials, attempts=attempts, qubits=block_qubits,
        q_z=q_z, q_x=q_x, readout_errors=readout_errors,
    )

    fit_totals = _detector_statistics(simulate_paths(
        **_path_rngs(fit_seed), include_posterior=False, **common,
    ))
    rules = {}
    for detector, totals in fit_totals.items():
        moments = totals.mean(axis=0), totals.std(axis=0)
        for schedule, looks in fit_looks.items():
            rules[detector, schedule] = fit_alarm_rule(
                totals, looks, target_false_alarm, moments=moments,
            )
    del fit_totals, totals
    noise_totals = _detector_statistics(simulate_paths(
        **_path_rngs(noise_seed), include_posterior=False, **common,
    ))
    noise_rates = {
        key: (np.mean(decision.first_alarm <= attempts), decision.rejected.mean())
        for key, decision in _decisions(noise_totals, noise_looks, rules, attempts, noise_ties)
    }
    del noise_totals

    # Reuse each attack path across both detectors, schedules, and alarm responses.
    results = []
    for eve_count, path_seed in zip(coalition_sizes, attack_seed.spawn(len(coalition_sizes))):
        paths = simulate_paths(
            **_path_rngs(path_seed), include_bit_posterior=False,
            intercept_probability=intercept_probability,
            eve_z_probabilities=(eve_p_z,) * eve_count, **common,
        )
        declared_at, guess = recovery_declarations(paths["posterior"], attempts)
        recovered = (declared_at <= attempts) & (guess == paths["secret"])
        key_agrees = paths["final_key_agrees"]
        attack_totals = _detector_statistics(paths)
        del paths

        for key, decision in _decisions(attack_totals, attack_looks, rules, attempts, attack_ties):
            detector, schedule = key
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
