"""Replay the reference BB84 comparison across finite calibration fits."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .alarm_statistics import (
    bernoulli_interval,
    exceeds_cutoff,
    jeffreys_rate,
    randomized_cutoff,
    round_percentage_looks,
    standardize,
)
from .bb84 import (
    DETECTORS,
    _null_standardization,
    _sample_looks,
    _scores_at_looks,
    bb84_config,
)


SEED = 20261202
TRIALS = 10_000
JOINT_CONFIDENCE = 0.95
OUTPUT = Path(__file__).resolve().parents[1] / "validation" / "results" / "bb84_finite_calibration.csv"


def _rate_models(rng, true_rates, config):
    yield "known", 0, 0, "", true_rates
    tail = (1 - JOINT_CONFIDENCE) / (2 * len(true_rates))
    for size in config.calibration_sizes:
        for fit in range(1, config.baseline_fits + 1):
            errors = rng.binomial(size, true_rates)
            counts = ":".join(map(str, errors))
            # Proposal §2 supplies the smoothed point fit. The joint bounds use
            # both tails for each state, with a Bonferroni allocation.
            yield "estimated", size, fit, counts, jeffreys_rate(errors, size)
            lower, upper = bernoulli_interval(errors, size, tail_probability=tail)
            for sides in product("LH", repeat=len(errors)):
                rates = np.where(np.asarray(sides) == "L", lower, upper)
                yield "".join(sides), size, fit, counts, rates


def run():
    config = bb84_config("broad")
    _, q_z, q_x = next(row for row in config.noise_profiles if row[0] == "Erven reference")
    true_rates = np.repeat([q_z, q_x], 2)
    budget = max(config.check_budgets)
    looks = round_percentage_looks(budget, config.look_fractions)
    rate_rng, cutoff_rng, evaluation_rng = map(
        np.random.default_rng, np.random.SeedSequence(SEED).spawn(3)
    )
    cutoff_data = _sample_looks(cutoff_rng, looks, 0, 0.5, trials=TRIALS, baseline=true_rates)
    scenarios = [(0.0, 0.5)] + [(0.025, p_z) for p_z in config.eve_z_probabilities]
    evaluation = [
        _sample_looks(evaluation_rng, looks, *scenario, trials=TRIALS, baseline=true_rates)
        for scenario in scenarios
    ]
    ties = evaluation_rng.random((len(scenarios), TRIALS, 1))
    rows = []
    for model, size, fit, counts, rates in _rate_models(rate_rng, true_rates, config):
        centers, scales = _null_standardization(looks, rates)
        fit_scores = _scores_at_looks(*cutoff_data, rates)
        evaluation_scores = np.stack([_scores_at_looks(*data, rates) for data in evaluation])
        for name, fit_maxima, maxima in (
            ("final", fit_scores[:, -1], evaluation_scores[:, :, -1]),
            (
                "scheduled",
                standardize(fit_scores, centers, scales).max(axis=1),
                standardize(evaluation_scores, centers, scales).max(axis=2),
            ),
        ):
            cutoff, tie_probability = randomized_cutoff(fit_maxima, config.target_false_alarm)
            alarm = exceeds_cutoff(maxima, cutoff, ties, tie_probability)
            decision_checks = str(budget) if name == "final" else ":".join(map(str, looks))
            for (fraction, eve_z), events in zip(scenarios, alarm.sum(axis=1)):
                for detector, count, threshold, tie in zip(DETECTORS, events, cutoff, tie_probability):
                    rows.append(dict(
                        schedule=name,
                        retained_budget=budget,
                        decision_checks=decision_checks,
                        true_q_z=q_z,
                        true_q_x=q_x,
                        score_rates=model,
                        calibration_per_state=size,
                        calibration_fit=fit,
                        joint_rate_confidence=JOINT_CONFIDENCE if size else None,
                        errors_z0_z1_xplus_xminus=counts,
                        qhat_z0=rates[0], qhat_z1=rates[1], qhat_xplus=rates[2], qhat_xminus=rates[3],
                        intercept_fraction=fraction,
                        eve_z_probability=eve_z,
                        detector=detector,
                        cutoff_trials=TRIALS,
                        target_false_alarm=config.target_false_alarm,
                        cutoff=threshold,
                        cutoff_tie_probability=tie,
                        alarm_count=count,
                        trials=TRIALS,
                        seed=SEED,
                    ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run().to_csv(OUTPUT, index=False, float_format="%.10g")
    print(f"Saved {OUTPUT}")
