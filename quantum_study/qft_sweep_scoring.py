"""Shared QFT alarm-rule fitting and replay, plus summaries for the sweep.

The simulator deliberately lives elsewhere.  This module consumes completed
path arrays, so the same physical trials and random alarm ties can be reused
for the ideal and hardware-informed endpoint modes.
"""

from dataclasses import dataclass
import json

import numpy as np

from .qft_exchange import CHECKS_PER_ATTEMPT, RECOVERY_CONFIDENCE, _checks_per_attempt


# Proposal §2 sets the schedule-wide false-alarm target. The project also
# applies the proposal's check-budget fractions to the attempt schedule.
TARGET_FALSE_ALARM = 0.05
FIXED_LOOK_FRACTIONS = (0.25, 0.5, 1.0)
PROPOSAL_CHECK_BUDGETS = (20, 50, 100)
PREPARED_STATE_DETECTOR = "Prepared-state check errors"
DETECTOR_FIELDS = {
    "Pooled check errors": "check_errors",
    "Joint-check surprisal": "joint_score",
    PREPARED_STATE_DETECTOR: "prepared_state_score",
}
DETECTORS = tuple(name for name in DETECTOR_FIELDS if name != PREPARED_STATE_DETECTOR)
POLICIES = ("reject", "reset")


@dataclass(frozen=True)
class Schedule:
    """A per-trial decision schedule in retained checks or attempts."""

    name: str
    looks: np.ndarray
    unit: str
    budget: int


@dataclass(frozen=True)
class AlarmRule:
    """Null calibration for all fresh-window lengths and one schedule cutoff."""

    centers: np.ndarray
    scales: np.ndarray
    cutoff: float
    tie_probability: float


@dataclass(frozen=True)
class ReplayResult:
    """When Bob first alarmed, whether he rejected the key, and whether he reset."""

    first_alarm: np.ndarray
    rejected: np.ndarray
    reset: np.ndarray


# Proposal §2 reports the first full attempt at which Eve reaches 99% confidence.
def recovery_declarations(posterior, attempts):
    """Return declaration attempts and guesses, using cap + 1 and -1 otherwise."""
    confident = posterior.max(axis=-1) >= RECOVERY_CONFIDENCE
    declared = confident.any(axis=1)
    first = confident.argmax(axis=1)
    attempt = np.where(declared, first + 1, attempts + 1)
    guess = np.full(len(posterior), -1)
    guess[declared] = posterior[declared, first[declared]].argmax(axis=1)
    return attempt, guess


def _field(setting, name, default=None):
    if isinstance(setting, dict):
        return setting.get(name, default)
    return getattr(setting, name, default)


def _percentage_looks(horizon, percentages):
    values = np.ceil(horizon * np.asarray(percentages)).astype(int)
    return np.unique(np.clip(values, 1, horizon))


def _constant_schedule(trials, values):
    values = np.asarray(values, dtype=int)
    return np.broadcast_to(values, (trials, len(values))).copy()


def make_schedule_catalog(setting, trials, seed):
    """Return the approved schedules, including stable absolute-time random looks.

    Proposal settings produce final-only and 25/50/100% schedules for each
    retained-check budget. Stress and mixed-basis settings use all four
    attempt schedules. The width extension uses the main fixed schedule.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    study = _field(setting, "study")
    attempts = int(_field(setting, "attempts"))
    fixed = _percentage_looks(attempts, FIXED_LOOK_FRACTIONS)
    schedules = {}
    if study == "proposal":
        check_cap = attempts * CHECKS_PER_ATTEMPT
        for budget in PROPOSAL_CHECK_BUDGETS:
            if budget > check_cap:
                continue
            entries = (
                ("checks_final", (budget,)),
                ("checks_scheduled", _percentage_looks(budget, FIXED_LOOK_FRACTIONS)),
            )
            for name, looks in entries:
                key = f"{name}_{budget}"
                schedules[key] = Schedule(
                    name, _constant_schedule(trials, looks), "checks", budget,
                )
        # Convert whole-attempt decisions to indices in retained-check arrays.
        schedules["attempt_25_50_100"] = Schedule(
            "attempt_25_50_100",
            _constant_schedule(trials, fixed * CHECKS_PER_ATTEMPT), "checks", check_cap,
        )
        return schedules

    schedules["attempt_25_50_100"] = Schedule(
        "attempt_25_50_100",
        _constant_schedule(trials, fixed), "attempts", attempts,
    )
    if study not in ("stress", "mixed"):
        return schedules

    schedules["attempt_10_50_90_100"] = Schedule(
        "attempt_10_50_90_100",
        _constant_schedule(trials, _percentage_looks(attempts, (0.1, 0.5, 0.9, 1.0))),
        "attempts", attempts,
    )
    schedules["attempt_last_two"] = Schedule(
        "attempt_last_two",
        _constant_schedule(trials, np.unique((max(1, attempts - 1), attempts))),
        "attempts", attempts,
    )
    # Choose 2--4 absolute decision times, always including the cap.  Padding
    # repeats the cap and replay ignores repeated looks.
    rng = np.random.default_rng(seed)
    random = np.full((trials, 4), attempts, dtype=int)
    for row, count in zip(random, rng.integers(2, 5, size=trials)):
        count = min(int(count), attempts)
        if count > 1:
            row[:count - 1] = np.sort(
                rng.choice(attempts - 1, size=count - 1, replace=False) + 1
            )
    schedules["attempt_random"] = Schedule(
        "attempt_random", random, "attempts", attempts,
    )
    return schedules


def make_tie_draws(trials, schedules, seed):
    """Return deterministic per-schedule draws, reusable across paired modes."""
    sequence = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    result = {}
    for (key, schedule), child in zip(sorted(schedules.items()), sequence.spawn(len(schedules))):
        # One draw is reused until a reset; each reset advances to a fresh draw.
        result[key] = np.random.default_rng(child).random(
            (trials, schedule.looks.shape[1] + 1)
        )
    return result


def _validate_increments(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("detector increments must be a nonempty trial-by-time matrix")
    if np.isnan(values).any() or np.isneginf(values).any():
        raise ValueError("detector increments cannot contain NaN or negative infinity")
    return values


def _prefixes(values):
    """Split cumulative evidence into finite sums and impossible-event counts."""
    values = _validate_increments(values)
    impossible = np.isposinf(values)
    return (
        np.cumsum(np.where(impossible, 0.0, values), axis=1),
        np.cumsum(impossible, axis=1),
    )


def _standardize(values, centers, scales):
    values = np.asarray(values, dtype=float)
    centers = np.asarray(centers, dtype=float)
    scales = np.asarray(scales, dtype=float)
    delta = values - centers
    scores = np.zeros_like(delta, dtype=float)
    np.divide(delta, scales, out=scores, where=scales > 0)
    scores[(scales == 0) & (delta > 0)] = np.inf
    scores[(scales == 0) & (delta < 0)] = -np.inf
    return scores


def _cutoff(maxima, target):
    if not np.isscalar(target) or not 0 < target < 1:
        raise ValueError("target false-alarm probability must lie strictly between zero and one")
    maxima = np.asarray(maxima, dtype=float)
    rank = int(np.ceil((1 - target) * len(maxima))) - 1
    cutoff = float(np.partition(maxima, rank)[rank])
    above = np.mean(maxima > cutoff)
    tied = np.mean(maxima == cutoff)
    tie = 0.0 if tied == 0 else float(np.clip((target - above) / tied, 0, 1))
    return cutoff, tie


def _null_moments(prefix, impossible):
    horizon = prefix.shape[1]
    centers = np.zeros(horizon)
    scales = np.zeros(horizon)
    for column in range(horizon):
        values = prefix[:, column]
        finite = impossible[:, column] == 0
        if finite.any():
            centers[column] = values[finite].mean()
            scales[column] = values[finite].std()
    return centers, scales


# Proposal §2 (Napieraj and Chuang, 2026) calibrates the chance of any
# alarm using the maximum across looks on noise-only trials.
def fit_alarm_rule(totals, looks, target, *, moments=None, impossible=None):
    """Fit a rule from cumulative null scores at common or per-trial looks."""
    columns = looks - 1
    if np.any((looks < 1) | (looks > totals.shape[1])):
        raise ValueError("schedule look lies outside the detector horizon")
    if looks.ndim == 2 and len(looks) != len(totals):
        raise ValueError("schedule and dataset trial counts differ")
    selected = totals[:, columns] if looks.ndim == 1 else np.take_along_axis(totals, columns, axis=1)
    if impossible is not None:
        selected[np.take_along_axis(impossible, np.atleast_2d(columns), axis=1) > 0] = np.inf
        moments = moments if moments is not None else _null_moments(totals, impossible)
    if moments is not None:
        centers, scales = moments
    elif looks.ndim == 1:
        # The focused study fits only common looks. Preserve the columnwise
        # reductions of the original indexed array for cutoff ties.
        centers, scales = np.zeros(totals.shape[1]), np.zeros(totals.shape[1])
        centers[columns], scales[columns] = selected.mean(axis=0), selected.std(axis=0)
    else:
        centers, scales = totals.mean(axis=0), totals.std(axis=0)
    maxima = _standardize(selected, centers[columns], scales[columns]).max(axis=1)
    cutoff, tie = _cutoff(maxima, target)
    return AlarmRule(centers, scales, cutoff, tie)


def fit_rules(dataset, schedules, target=TARGET_FALSE_ALARM):
    """Fit schedule-wide null rules; return ``{(detector, key): AlarmRule}``."""
    result = {}
    for detector, field in DETECTOR_FIELDS.items():
        if field not in dataset:
            continue
        prefix, impossible = _prefixes(dataset[field])
        moments = _null_moments(prefix, impossible)
        for key, schedule in schedules.items():
            result[detector, key] = fit_alarm_rule(
                prefix, schedule.looks, target, moments=moments, impossible=impossible,
            )
    if not result:
        raise ValueError("dataset contains no supported detector fields")
    return result


# The reset policy in validation/MODEL_NOTES.md#glossary keeps the same key.
def replay_alarm(
    totals, looks, budget, rule, ties, *, reset=False,
    impossible=None, tie_at_reset_look=False,
):
    """Apply a fitted rule, optionally clearing Bob's evidence at interim alarms."""
    trials = len(totals)
    first = np.full(trials, budget + 1, dtype=int)
    rejected = np.zeros(trials, dtype=bool)
    last_reset = np.zeros(trials, dtype=int)
    discarded = np.zeros(trials, dtype=totals.dtype)
    discarded_impossible = np.zeros(trials, dtype=int)
    tie_index = np.zeros(trials, dtype=int)
    previous = np.zeros(trials, dtype=int)
    rows = np.arange(trials)
    if looks.ndim == 1:
        looks = np.broadcast_to(looks, (trials, len(looks)))
    for index, look in enumerate(looks.T, start=1):
        active = (look != previous) & ~rejected
        if not active.any():
            continue
        columns = look - 1
        window = columns - last_reset
        values = totals[rows, columns] - discarded
        if impossible is not None:
            counts = impossible[rows, columns]
            values[counts > discarded_impossible] = np.inf
        scores = _standardize(values, rule.centers[window], rule.scales[window])
        tie = ties[rows, np.minimum(tie_index, ties.shape[1] - 1)]
        crossing = active & (
            (scores > rule.cutoff) | ((scores == rule.cutoff) & (tie < rule.tie_probability))
        )
        first[crossing] = np.minimum(first[crossing], look[crossing])
        if reset:
            final = look == budget
            rejected |= crossing & final
            resetting = crossing & ~final
            last_reset[resetting] = look[resetting]
            discarded[resetting] = totals[rows[resetting], columns[resetting]]
            if impossible is not None:
                discarded_impossible[resetting] = counts[resetting]
            # The notebook comparison indexes its pre-drawn uniforms by the
            # look that caused the reset. The sweep indexes by reset count.
            if tie_at_reset_look:
                tie_index[resetting] = index
            else:
                tie_index[resetting] += 1
        else:
            rejected |= crossing
        previous[active] = look[active]
    return ReplayResult(first, rejected, last_reset > 0)


def replay(dataset, rules, schedules, ties, collect_reset=True):
    """Replay every fitted detector/schedule; return trial arrays by policy.

    Positive-infinite increments are tracked as event counts, so reset windows
    never evaluate the undefined expression ``inf - inf``.
    """
    output = {}
    policies = POLICIES if collect_reset else ("reject",)
    by_detector = {}
    for detector, field in DETECTOR_FIELDS.items():
        if field in dataset:
            by_detector[detector] = _prefixes(dataset[field])
    for (detector, key), rule in rules.items():
        prefix, impossible = by_detector[detector]
        schedule = schedules[key]
        for policy in policies:
            output[detector, key, policy] = replay_alarm(
                prefix, schedule.looks, schedule.budget, rule, ties[key],
                reset=policy == "reset", impossible=impossible,
            )
    return output


def setting_fields(setting, *, compact=True):
    biases = tuple(_field(setting, "eve_z_probabilities", ()))
    separators = (",", ":") if compact else None
    return {
        "setting_id": _field(setting, "setting_id"),
        "study": _field(setting, "study"),
        "block_qubits": int(_field(setting, "block_qubits")),
        "attempts": int(_field(setting, "attempts")),
        "noise_name": _field(setting, "noise_name"),
        "q_z": float(_field(setting, "q_z")),
        "q_x": float(_field(setting, "q_x")),
        "eve_count": len(biases),
        "intercept_probability": float(_field(setting, "intercept_probability")),
        "eve_z_probabilities": json.dumps(biases, separators=separators),
        "redraw_probability": float(_field(setting, "redraw_probability")),
        "confirmation": bool(_field(setting, "confirmation", False)),
    }


def _event_masks(dataset, result, schedule):
    trials = len(result.rejected)
    secret = np.asarray(dataset["secret"], dtype=int)
    declaration = np.asarray(dataset["declaration"], dtype=int)
    guess = np.asarray(dataset["guess"], dtype=int)
    agrees = np.asarray(dataset["final_key_agrees"], dtype=bool)
    if not all(len(array) == trials for array in (secret, declaration, guess, agrees)):
        raise ValueError("attack outcome fields and replay trial counts differ")
    cap_time = schedule.budget
    declared_time = declaration * CHECKS_PER_ATTEMPT if schedule.unit == "checks" else declaration
    bob_first = (result.first_alarm <= cap_time) & (result.first_alarm <= declared_time)
    eve_first = (declared_time <= cap_time) & (declared_time < result.first_alarm)
    correct = eve_first & (guess == secret)
    incorrect = eve_first & ~correct
    declared_correct = (declared_time <= cap_time) & (guess == secret)
    outcomes = {
        "bob_alarm_first": bob_first,
        "any_alarm_count": result.first_alarm <= schedule.budget,
        "correct_recovery": correct,
        "incorrect_recovery": incorrect,
        "reached_cap": ~(bob_first | eve_first),
    }
    # The simulator exposes Bob's decoded-key agreement only at the complete
    # session cap.  Do not mislabel it as an outcome of an earlier check budget.
    complete = schedule.unit == "attempts" or schedule.budget == dataset["check_errors"].shape[1]
    if complete:
        accepted = ~result.rejected & agrees
        outcomes.update(
            accepted=accepted,
            exposed=accepted & declared_correct,
            final_key_agreement_count=agrees,
        )
    else:
        outcomes.update(accepted=None, exposed=None, final_key_agreement_count=None)
    return outcomes


def _costs(result, schedule, block_qubits, policy):
    # A reset continues the physical exchange.  Only the reject policy stops
    # at its first alarm; all other sessions reach the schedule cap.
    stopping = result.first_alarm if policy == "reject" else schedule.budget
    if schedule.unit == "checks":
        retained = np.where(result.rejected, stopping, schedule.budget)
        checks = retained
        checks_per_block = block_qubits // 2
        if checks_per_block < 1:
            raise ValueError("check-unit schedules require blocks of at least two qubits")
        transmissions = (
            (retained + checks_per_block - 1) // checks_per_block
        ) * block_qubits * 2
    else:
        completed = np.where(result.rejected, stopping, schedule.budget)
        checks_per_attempt = _checks_per_attempt(block_qubits)
        checks = checks_per_attempt * completed
        transmissions = 2 * (4 + checks_per_attempt) * completed
    return float(np.mean(checks)), float(np.mean(transmissions))


def summarize_mode(
    setting, mode, fit_trials, schedules, noise_replays, attack_dataset, attack_replays,
):
    """Return ``(summary_rows, event_masks)`` for one endpoint mode."""
    rows = []
    events = {}
    base = setting_fields(setting)
    for key, attack in attack_replays.items():
        detector, schedule_key, policy = key
        schedule = schedules[schedule_key]
        noise = noise_replays[key]
        masks = _event_masks(attack_dataset, attack, schedule)
        mean_checks, mean_transmissions = _costs(
            attack, schedule, int(_field(setting, "block_qubits")), policy,
        )
        row = {
            **base,
            "detector": detector,
            "schedule": schedule.name,
            "policy": policy,
            "retained_check_budget": schedule.budget if schedule.unit == "checks" else None,
            "fit_trials": int(fit_trials),
            "mode": mode,
            "trials": len(attack.rejected),
            "noise_trials": len(noise.rejected),
            "noise_alarm_count": int(np.count_nonzero(noise.first_alarm <= schedule.budget)),
            "noise_reject_count": int(np.count_nonzero(noise.rejected)),
            **{name: None if mask is None else int(np.count_nonzero(mask))
               for name, mask in masks.items()},
            "mean_checks": mean_checks,
            "mean_qubit_transmissions": mean_transmissions,
        }
        rows.append(row)
        events[key] = masks
    return rows, events


def summarize_paired(setting, fit_trials, schedules, ideal_events, hardware_events):
    """Return paired discordance-count rows for matching ideal/hardware trials."""
    rows = []
    base = setting_fields(setting)
    for key in ideal_events:
        if key not in hardware_events:
            raise ValueError("ideal and hardware replay keys differ")
        detector, schedule_key, policy = key
        schedule = schedules[schedule_key]
        row = {
            **base,
            "detector": detector,
            "schedule": schedule.name,
            "policy": policy,
            "retained_check_budget": schedule.budget if schedule.unit == "checks" else None,
            "fit_trials": int(fit_trials),
            "trials": len(next(iter(ideal_events[key].values()))),
        }
        for metric in (
            "bob_alarm_first", "any_alarm_count", "correct_recovery", "accepted",
            "exposed", "final_key_agreement_count",
        ):
            ideal = ideal_events[key][metric]
            hardware = hardware_events[key][metric]
            if ideal is None or hardware is None:
                row[f"{metric}_both"] = None
                row[f"{metric}_ideal_only"] = None
                row[f"{metric}_hardware_only"] = None
                row[f"{metric}_neither"] = None
                continue
            row[f"{metric}_both"] = int(np.count_nonzero(ideal & hardware))
            row[f"{metric}_ideal_only"] = int(np.count_nonzero(ideal & ~hardware))
            row[f"{metric}_hardware_only"] = int(np.count_nonzero(~ideal & hardware))
            row[f"{metric}_neither"] = int(np.count_nonzero(~ideal & ~hardware))
        rows.append(row)
    return rows


def summarize_by_secret(setting, mode, fit_trials, schedules, events, secret):
    """Return attack counts by repeated four-bit secret for selected replay keys."""
    secret = np.asarray(secret, dtype=int)
    rows = []
    base = setting_fields(setting)
    for key, masks in events.items():
        detector, schedule_key, policy = key
        schedule = schedules[schedule_key]
        for value in range(16):
            selected = secret == value
            rows.append({
                **base,
                "detector": detector,
                "schedule": schedule.name,
                "policy": policy,
                "retained_check_budget": schedule.budget if schedule.unit == "checks" else None,
                "fit_trials": int(fit_trials),
                "mode": mode,
                "secret": value,
                "trials": int(np.count_nonzero(selected)),
                **{name: None if mask is None else int(np.count_nonzero(mask & selected))
                   for name, mask in masks.items()},
            })
    return rows
