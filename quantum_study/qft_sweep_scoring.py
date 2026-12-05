"""Shared QFT alarm-rule fitting and replay, plus summaries for the sweep.

The simulator deliberately lives elsewhere.  This module consumes completed
path arrays, so the same physical trials and random alarm ties can be reused
for the ideal and hardware-informed endpoint modes.
"""

from dataclasses import dataclass

import numpy as np

from .alarm_statistics import randomized_cutoff, standardize as _standardize
from .qft_exchange import (
    CHECKS_PER_ATTEMPT, RECOVERY_CONFIDENCE, _checks_per_attempt,
    _validate_recovery_confidence,
)
from .qft_sweep_grid import EXTENDED_SCHEDULE_STUDIES, percentage_looks, random_looks


# Proposal §2 sets the schedule-wide false-alarm target.
TARGET_FALSE_ALARM = 0.05
PROPOSAL_CHECK_BUDGETS = (20, 50, 100)
POOLED_DETECTOR = "Pooled check errors"
PREPARED_STATE_DETECTOR = "Prepared-state check errors"
DETECTOR_FIELDS = {
    POOLED_DETECTOR: "check_errors",
    "Joint-check surprisal": "joint_score",
    PREPARED_STATE_DETECTOR: "prepared_state_score",
}
POLICIES = ("reject", "reset")


def detector_arrays(dataset):
    return ((name, dataset[field]) for name, field in DETECTOR_FIELDS.items() if field in dataset)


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


# Proposal §2 reports the first full attempt at which Eve reaches the configured confidence.
def recovery_declarations(posterior, attempts, confidence=RECOVERY_CONFIDENCE):
    """Return declaration attempts and guesses, using cap + 1 and -1 otherwise."""
    confident = posterior.max(axis=-1) >= _validate_recovery_confidence(confidence)
    declared = confident.any(axis=1)
    first = confident.argmax(axis=1)
    attempt = np.where(declared, first + 1, attempts + 1)
    guess = np.full(len(posterior), -1)
    guess[declared] = posterior[declared, first[declared]].argmax(axis=1)
    return attempt, guess


def prepare_scoring_paths(
    paths_by_mode, attempts, *, attack, check_units, confidence=RECOVERY_CONFIDENCE,
):
    """Adapt paired path arrays to the scorer's detector and outcome fields."""
    if attack:
        shared_paths = next(iter(paths_by_mode.values()))
        declaration, guess = recovery_declarations(shared_paths["posterior"], attempts, confidence)
    for paths in paths_by_mode.values():
        if attack:
            paths.pop("posterior")
            paths.update(declaration=declaration, guess=guess)
        if check_units:
            paths.update(
                check_errors=paths.pop("check_error_increments"),
                joint_score=paths.pop("joint_score_increments"),
                prepared_state_score=paths.pop("prepared_state_score_increments"),
            )
    return paths_by_mode


def _field(setting, name, default=None):
    if isinstance(setting, dict):
        return setting.get(name, default)
    return getattr(setting, name, default)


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
    check_units = study == "proposal"
    checks_per_look = CHECKS_PER_ATTEMPT if check_units else 1
    budget_cap = attempts * checks_per_look
    schedules = {}
    if check_units:
        for budget in PROPOSAL_CHECK_BUDGETS:
            if budget > budget_cap:
                continue
            entries = (
                ("checks_final", (budget,)),
                ("checks_scheduled", percentage_looks(budget)),
            )
            for name, looks in entries:
                key = f"{name}_{budget}"
                schedules[key] = Schedule(
                    name, _constant_schedule(trials, looks), "checks", budget,
                )
    # Convert the common attempt schedule to retained checks for proposal rows.
    fixed = {"attempt_25_50_100": percentage_looks(attempts) * checks_per_look}
    extended = study in EXTENDED_SCHEDULE_STUDIES
    if extended:
        fixed["attempt_10_50_90_100"] = percentage_looks(attempts, (0.1, 0.5, 0.9, 1.0))
        fixed["attempt_last_two"] = np.unique((max(1, attempts - 1), attempts))
    unit = "checks" if check_units else "attempts"
    for name, looks in fixed.items():
        schedules[name] = Schedule(name, _constant_schedule(trials, looks), unit, budget_cap)
    if extended:
        looks = random_looks(np.random.default_rng(seed), trials, attempts)
        schedules["attempt_random"] = Schedule("attempt_random", looks, unit, budget_cap)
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


def _prefixes(values):
    """Split cumulative evidence into finite sums and impossible-event counts."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("detector increments must be a nonempty trial-by-time matrix")
    if np.isnan(values).any() or np.isneginf(values).any():
        raise ValueError("detector increments cannot contain NaN or negative infinity")
    impossible = np.isposinf(values)
    return (
        np.cumsum(np.where(impossible, 0.0, values), axis=1),
        np.cumsum(impossible, axis=1),
    )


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
    cutoff, tie = randomized_cutoff(maxima, target)
    return AlarmRule(centers, scales, float(cutoff), float(tie))


def fit_rules(dataset, schedules, target=TARGET_FALSE_ALARM):
    """Fit schedule-wide null rules; return ``{(detector, key): AlarmRule}``."""
    result = {}
    for detector, values in detector_arrays(dataset):
        prefix, impossible = _prefixes(values)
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
    by_detector = {detector: _prefixes(values) for detector, values in detector_arrays(dataset)}
    for (detector, key), rule in rules.items():
        prefix, impossible = by_detector[detector]
        schedule = schedules[key]
        for policy in policies:
            output[detector, key, policy] = replay_alarm(
                prefix, schedule.looks, schedule.budget, rule, ties[key],
                reset=policy == "reset", impossible=impossible,
            )
    return output


def first_events(alarm, declaration, budget):
    """Mark which event came first within the budget, giving Bob ties."""
    return (
        (alarm <= budget) & (alarm <= declaration),
        (declaration <= budget) & (declaration < alarm),
    )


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
    bob_first, eve_first = first_events(result.first_alarm, declared_time, cap_time)
    correct_guess = guess == secret
    outcomes = {
        "bob_alarm_first": bob_first,
        "any_alarm_count": result.first_alarm <= schedule.budget,
        "correct_recovery": eve_first & correct_guess,
        "incorrect_recovery": eve_first & ~correct_guess,
        "reached_cap": ~(bob_first | eve_first),
    }
    # The simulator exposes Bob's decoded-key agreement only at the complete
    # session cap.  Do not mislabel it as an outcome of an earlier check budget.
    complete = schedule.unit == "attempts" or schedule.budget == dataset["check_errors"].shape[1]
    if complete:
        accepted = ~result.rejected & agrees
        outcomes.update(
            accepted=accepted,
            exposed=accepted & (declared_time <= cap_time) & correct_guess,
            final_key_agreement_count=agrees,
        )
    else:
        outcomes.update(accepted=None, exposed=None, final_key_agreement_count=None)
    return outcomes


def mean_attempt_costs(completed, block_qubits):
    """Count checks and qubits sent on both legs of complete attempts."""
    checks = _checks_per_attempt(block_qubits)
    transmissions = 2 * (4 + checks)
    return float(np.mean(completed * checks)), float(np.mean(completed * transmissions))


def _costs(result, schedule, block_qubits, policy):
    # A reset continues the physical exchange.  Only the reject policy stops
    # at its first alarm; all other sessions reach the schedule cap.
    completed = np.where(
        result.rejected & (policy == "reject"), result.first_alarm, schedule.budget,
    )
    if schedule.unit != "checks":
        return mean_attempt_costs(completed, block_qubits)
    checks_per_block = block_qubits // 2
    if checks_per_block < 1:
        raise ValueError("check-unit schedules require blocks of at least two qubits")
    transmissions = (
        (completed + checks_per_block - 1) // checks_per_block
    ) * block_qubits * 2
    return float(np.mean(completed)), float(np.mean(transmissions))


def _row_prefix(base, key, schedules, fit_trials):
    detector, schedule_key, policy = key
    schedule = schedules[schedule_key]
    return schedule, {
        **base,
        "detector": detector,
        "schedule": schedule.name,
        "policy": policy,
        "retained_check_budget": schedule.budget if schedule.unit == "checks" else None,
        "fit_trials": int(fit_trials),
    }


def _event_counts(masks, selected=None):
    return {
        name: None if mask is None else int(np.count_nonzero(
            mask if selected is None else mask & selected
        ))
        for name, mask in masks.items()
    }


def summarize_mode(
    setting, mode, fit_trials, schedules, noise_replays, attack_dataset, attack_replays,
):
    """Return ``(summary_rows, event_masks)`` for one endpoint mode."""
    rows = []
    events = {}
    base = setting.fields()
    for key, attack in attack_replays.items():
        schedule, row = _row_prefix(base, key, schedules, fit_trials)
        noise = noise_replays[key]
        masks = _event_masks(attack_dataset, attack, schedule)
        mean_checks, mean_transmissions = _costs(
            attack, schedule, setting.block_qubits, key[2],
        )
        row.update({
            "mode": mode,
            "trials": len(attack.rejected),
            "noise_trials": len(noise.rejected),
            "noise_alarm_count": int(np.count_nonzero(noise.first_alarm <= schedule.budget)),
            "noise_reject_count": int(np.count_nonzero(noise.rejected)),
            **_event_counts(masks),
            "mean_checks": mean_checks,
            "mean_qubit_transmissions": mean_transmissions,
        })
        rows.append(row)
        events[key] = masks
    return rows, events


def summarize_paired(setting, fit_trials, schedules, ideal_events, hardware_events):
    """Return paired discordance-count rows for matching ideal/hardware trials."""
    if ideal_events.keys() != hardware_events.keys():
        raise ValueError("ideal and hardware replay keys differ")
    rows = []
    base = setting.fields()
    for key in ideal_events:
        _, row = _row_prefix(base, key, schedules, fit_trials)
        trial_mask = np.asarray(ideal_events[key]["bob_alarm_first"])
        if trial_mask.ndim != 1 or not trial_mask.size:
            raise ValueError("paired outcomes require a nonempty one-dimensional trial axis")
        row["trials"] = trial_mask.size
        for metric in (
            "bob_alarm_first", "any_alarm_count", "correct_recovery", "accepted",
            "exposed", "final_key_agreement_count",
        ):
            ideal = ideal_events[key][metric]
            hardware = hardware_events[key][metric]
            if ideal is None and hardware is None:
                counts = (None,) * 4
            else:
                ideal, hardware = np.asarray(ideal), np.asarray(hardware)
                if any(
                    mask.shape != (row["trials"],) or mask.dtype != np.dtype(bool)
                    for mask in (ideal, hardware)
                ):
                    raise ValueError(f"paired {metric} outcomes must contain a Boolean value per shared trial")
                both = int(np.count_nonzero(ideal & hardware))
                ideal_only = int(np.count_nonzero(ideal)) - both
                hardware_only = int(np.count_nonzero(hardware)) - both
                neither = row["trials"] - both - ideal_only - hardware_only
                counts = both, ideal_only, hardware_only, neither
            row.update((f"{metric}_{suffix}", count) for suffix, count in zip(
                ("both", "ideal_only", "hardware_only", "neither"), counts,
            ))
        rows.append(row)
    return rows


def summarize_by_secret(setting, mode, fit_trials, schedules, events, secret):
    """Return attack counts by repeated four-bit secret for selected replay keys."""
    secret = np.asarray(secret, dtype=int)
    rows = []
    base = setting.fields()
    for key, masks in events.items():
        _, prefix = _row_prefix(base, key, schedules, fit_trials)
        for value in range(16):
            selected = secret == value
            rows.append({
                **prefix,
                "mode": mode,
                "secret": value,
                "trials": int(np.count_nonzero(selected)),
                **_event_counts(masks, selected),
            })
    return rows
