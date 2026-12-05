"""Run the paired repeated-secret sweep locally and resume by setting.

The Gate Baseline file supplies only Bob's assignment probabilities. This
runner never constructs a Runtime service or sends circuits to a QPU.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from math import isfinite
from os import getpid
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import scipy

from .qft_exchange import RECOVERY_CONFIDENCE, simulate_paired_paths
from .qft_study import load_gate_baseline
from . import qft_sweep_scoring as scoring
from .qft_sweep_grid import (
    EXTENDED_SCHEDULE_STUDIES, MODES, PUBLISHED_RESULTS, SWEEP_PROFILES,
    build_settings, group_settings,
)


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results/gate_baseline_hardware.json"
MAIN_SEED = 20261122
CONFIRMATION_SEED = 20261123
ATTACK_TRIALS = 1_024
CONFIRMATION_TRIALS = 10_240
HOLDOUT_TRIALS = 4_096
PILOT_TRIALS = 256
PROPOSAL_FITS = (1_000, 10_000)
EXTENSION_FITS = (4_096,)
RESULT_TABLES = ("summary", "paired", "by_secret")


def _stable_seed(seed, name, purpose):
    digest = sha256(f"{name}/{purpose}".encode()).digest()[:16]
    return np.random.SeedSequence([seed, *map(int, np.frombuffer(digest, dtype="<u4"))])


def _raw_paths(
    setting, name, purpose, trials, readout, *, attack=False, seed=MAIN_SEED,
    recovery_confidence=RECOVERY_CONFIDENCE, check_units=False,
):
    """Generate paired paths before replacing the posterior with declarations."""
    physical_seed, ideal_seed, hardware_seed = _stable_seed(seed, name, purpose).spawn(3)
    return simulate_paired_paths(
        np.random.default_rng(physical_seed), endpoint_modes=dict(zip(MODES, ((0.0, 0.0), readout))),
        endpoint_rngs=dict(zip(MODES, map(np.random.default_rng, (ideal_seed, hardware_seed)))),
        trials=trials, qubits=setting.block_qubits, q_z=setting.q_z, q_x=setting.q_x,
        attempts=setting.attempts, include_prepared_state=True, include_posterior=attack,
        include_bit_posterior=False, balanced_secrets=attack,
        include_check_increments=check_units,
        intercept_probability=setting.intercept_probability if attack else 0.0,
        eve_z_probabilities=setting.eve_z_probabilities if attack else (),
        redraw_probability=setting.redraw_probability if attack else 1.0,
        recovery_confidence=recovery_confidence,
    )


def _paths(
    setting, name, purpose, trials, readout, *, attack=False, seed=MAIN_SEED,
    recovery_confidence=RECOVERY_CONFIDENCE,
):
    check_units = setting.study == "proposal"
    simulated = _raw_paths(
        setting, name, purpose, trials, readout, attack=attack, seed=seed,
        recovery_confidence=recovery_confidence, check_units=check_units,
    )
    return scoring.prepare_scoring_paths(
        simulated, setting.attempts, attack=attack, check_units=check_units,
        confidence=recovery_confidence,
    )


def _attack_batch_seeds(trials):
    """Name the screening draw and the independent additions in order."""
    yield "attack", MAIN_SEED
    for batch in range((trials - ATTACK_TRIALS) // ATTACK_TRIALS):
        yield f"confirm-{batch}", CONFIRMATION_SEED


def _attack_cohort(
    setting, readout, trials, *, recovery_confidence=RECOVERY_CONFIDENCE, screen=None,
):
    """Return the published screen or combined cohort with its original seed layout."""
    if trials not in (ATTACK_TRIALS, CONFIRMATION_TRIALS):
        raise ValueError(
            f"attack trials must be {ATTACK_TRIALS:,} (screen) or "
            f"{CONFIRMATION_TRIALS:,} (combined)"
        )
    # Each batch contributes the same number of paths for all sixteen keys.
    batches = [
        screen if purpose == "attack" and screen is not None else _paths(
            setting, setting.setting_id, purpose, ATTACK_TRIALS, readout, attack=True, seed=seed,
            recovery_confidence=recovery_confidence,
        )
        for purpose, seed in _attack_batch_seeds(trials)
    ]
    if len(batches) == 1:
        return batches[0]
    return {
        mode: {name: np.concatenate([batch[mode][name] for batch in batches])
               for name in batches[0][mode]}
        for mode in MODES
    }


def _attack_paths(setting, readout):
    screen = _attack_cohort(setting, readout, ATTACK_TRIALS)
    yield "screen", screen
    if setting.confirmation:
        yield "combined", _attack_cohort(
            setting, readout, CONFIRMATION_TRIALS, screen=screen,
        )


def _final_write(path, content):
    temporary = path.with_suffix(f"{path.suffix}.{getpid()}.tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8") as target:
            json.dump(content, target, separators=(",", ":"), allow_nan=False)
    else:
        temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_jobs(groups, workers, function, *shared):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, name, settings, *shared): name
                   for name, settings in groups.items()}
        for future in as_completed(futures):
            yield futures[future], future.result()


def _pilot_group(name, settings, readout):
    setting = max(settings, key=lambda s: (
        s.eve_count, s.redraw_probability < 1, s.intercept_probability,
    ))
    start = monotonic()
    # Allocate calibration time separately from path generation with attacks.
    fit = _paths(setting, name, "pilot-fit", PILOT_TRIALS, readout)
    fit_seconds = monotonic() - start
    start = monotonic()
    attack = _paths(setting, name, "pilot-attack", PILOT_TRIALS, readout, attack=True)
    attack_seconds = monotonic() - start
    first, second = (attack[mode] for mode in MODES)
    for field in ("secret", "declaration", "guess"):
        np.testing.assert_array_equal(first[field], second[field])
    np.testing.assert_array_equal(np.bincount(first["secret"], minlength=16), PILOT_TRIALS // 16)
    assert all(not np.isnan(paths["joint_score"]).any() for paths in fit.values())
    total_fit_paths = sum(PROPOSAL_FITS if settings[0].study == "proposal" else EXTENSION_FITS) + HOLDOUT_TRIALS
    total_attack_paths = sum(CONFIRMATION_TRIALS if s.confirmation else ATTACK_TRIALS
                             for s in settings)
    estimate = (fit_seconds * total_fit_paths + attack_seconds * total_attack_paths) / PILOT_TRIALS
    return {"fit_seconds": fit_seconds, "attack_seconds": attack_seconds,
            "estimated_group_seconds": estimate}


def _fit(setting, name, size, data, *, target_false_alarm=scoring.TARGET_FALSE_ALARM):
    schedules = scoring.make_schedule_catalog(
        setting, size, _stable_seed(MAIN_SEED, name, f"fit-looks-{size}"),
    )
    return {mode: scoring.fit_rules(data[mode], schedules, target=target_false_alarm)
            for mode in MODES}


def _replay(setting, name, purpose, data, fit_plans):
    trials = len(data[MODES[0]]["secret"])
    # Keep the screening schedules intact when appending independent attack paths.
    batch_size = ATTACK_TRIALS if purpose == "attack" else trials
    catalogues = [
        scoring.make_schedule_catalog(
            setting, min(batch_size, trials - offset),
            _stable_seed(MAIN_SEED, name, f"{purpose}-looks-{offset}"),
        )
        for offset in range(0, trials, batch_size)
    ]
    schedules = catalogues[0]
    if len(catalogues) > 1:
        schedules = {
            key: replace(first, looks=np.concatenate([batch[key].looks for batch in catalogues]))
            for key, first in schedules.items()
        }
    ties = scoring.make_tie_draws(trials, schedules, _stable_seed(MAIN_SEED, name, f"{purpose}-ties"))
    return schedules, {
        size: {mode: scoring.replay(data[mode], rules[mode], schedules, ties,
                                   collect_reset=setting.study in EXTENDED_SCHEDULE_STUDIES)
               for mode in MODES}
        for size, rules in fit_plans.items()
    }


def _score_attack(setting, paths, fit_plans, holdout):
    schedules, evaluated = _replay(setting, setting.setting_id, "attack", paths, fit_plans)
    output = {name: [] for name in RESULT_TABLES}
    primary_fit = max(fit_plans)
    for size, replays in evaluated.items():
        events = {}
        for mode in MODES:
            rows, events[mode] = scoring.summarize_mode(
                setting, mode, size, schedules, holdout[size][mode], paths[mode], replays[mode],
            )
            output["summary"].extend(rows)
            if size == primary_fit:
                primary = {key: value for key, value in events[mode].items()
                           if key[1:] == ("attempt_25_50_100", "reject")}
                output["by_secret"].extend(scoring.summarize_by_secret(
                    setting, mode, size, schedules, primary, paths[mode]["secret"],
                ))
        output["paired"].extend(scoring.summarize_paired(
            setting, size, schedules, events[MODES[0]], events[MODES[1]],
        ))
    return output


def _manifest(settings, readout, baseline, *, baseline_path=BASELINE,
              target_false_alarm=scoring.TARGET_FALSE_ALARM):
    baseline_path = baseline_path.resolve()
    return {
        "study": "QFT repeated secret with paired Bob readout models",
        "main_seed": MAIN_SEED,
        "confirmation_seed": CONFIRMATION_SEED,
        "fit_trials": {"proposal": PROPOSAL_FITS, "extensions": EXTENSION_FITS},
        "held_out_noise_trials_per_group": HOLDOUT_TRIALS,
        "recovery_confidence": RECOVERY_CONFIDENCE,
        "any_alarm_target": target_false_alarm,
        "new_hardware_jobs": 0,
        "baseline": {
            "file": str(baseline_path.relative_to(ROOT) if baseline_path.is_relative_to(ROOT)
                        else baseline_path.name),
            "sha256": sha256(baseline_path.read_bytes()).hexdigest(),
            "backend": baseline["backend"], "job_id": baseline["job_id"],
            "saved_at": baseline["saved_at"], "physical_qubit": baseline["physical_qubit"],
            "assignment_counts": {str(bit): [baseline[f"errors_{bit}"], baseline[f"shots_{bit}"]]
                                  for bit in (0, 1)},
            "assignment_probabilities_p01_p10": readout,
        },
        "versions": {"python": python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__},
        "source_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("alarm_statistics.py", "qft_exchange.py", "qft_study.py",
                                       "qft_sweep_grid.py", "qft_sweep.py", "qft_sweep_scoring.py")},
        "calibration_groups": len(group_settings(settings)),
        "physical_settings": len(settings),
        "readout_modes": MODES,
        "attack_setting_mode_cells": len(MODES) * len(settings),
        "paired_attack_sessions": sum(CONFIRMATION_TRIALS if s.confirmation else ATTACK_TRIALS
                                      for s in settings),
        "ordinary_attack_trials_per_cell": ATTACK_TRIALS,
        "confirmation_attack_trials_per_cell": CONFIRMATION_TRIALS,
        "cohorts": {
            "screen": f"{ATTACK_TRIALS:,} trials for every setting",
            "combined": (f"Screen plus {CONFIRMATION_TRIALS - ATTACK_TRIALS:,} additional "
                         f"trials for {sum(s.confirmation for s in settings)} prespecified settings"),
        },
        "settings": [setting.fields(compact=False) for setting in settings],
    }


def _group_run(name, settings, readout, work, deadline, target_false_alarm):
    missing = [setting for setting in settings if not (work / f"{setting.setting_id}.json.gz").exists()]
    done = len(settings) - len(missing)
    if not missing or monotonic() >= deadline:
        return done, len(settings)
    reference = settings[0]
    fit_plans = {
        size: _fit(reference, name, size, _paths(
            reference, name, f"fit-{size}", size, readout,
        ), target_false_alarm=target_false_alarm)
        for size in (PROPOSAL_FITS if reference.study == "proposal" else EXTENSION_FITS)
    }
    _, holdout = _replay(reference, name, "holdout", _paths(
        reference, name, "holdout", HOLDOUT_TRIALS, readout,
    ), fit_plans)
    for setting in missing:
        if monotonic() >= deadline:
            break
        result = {name: [] for name in RESULT_TABLES}
        for cohort, trial_paths in _attack_paths(setting, readout):
            for name, rows in _score_attack(setting, trial_paths, fit_plans, holdout).items():
                result[name].extend({**row, "cohort": cohort} for row in rows)
        _final_write(work / f"{setting.setting_id}.json.gz", result)
        done += 1
    return done, len(settings)


def _plan_fingerprint(manifest):
    return sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _matching_publication(output, fingerprint):
    try:
        saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        hashes = saved["result_sha256"]
        return saved["plan_fingerprint"] == fingerprint and set(hashes) == set(RESULT_TABLES) and all(
            sha256((output / f"{name}.csv.gz").read_bytes()).hexdigest() == hashes[name]
            for name in RESULT_TABLES
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _compile_outputs(settings, work, output, manifest):
    fingerprint = _plan_fingerprint(manifest)
    if output.exists():
        if _matching_publication(output, fingerprint):
            return
        raise FileExistsError(f"Output already exists. Choose a new directory: {output}")

    rows = {name: [] for name in RESULT_TABLES}
    for setting in settings:
        with gzip.open(work / f"{setting.setting_id}.json.gz", "rt", encoding="utf-8") as artifact:
            cell = json.load(artifact)
        for name in RESULT_TABLES:
            if not cell[name] or any(row["setting_id"] != setting.setting_id for row in cell[name]):
                raise ValueError(f"Invalid {name} checkpoint for {setting.setting_id}")
            rows[name].extend(cell[name])

    # Publish the complete generation in one move on the destination volume.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary)
        hashes = {}
        for name, records in rows.items():
            table = staged / f"{name}.csv.gz"
            pd.DataFrame.from_records(records).to_csv(
                table, index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.10g",
            )
            hashes[name] = sha256(table.read_bytes()).hexdigest()
        _final_write(staged / "manifest.json", {
            **manifest,
            "plan_fingerprint": fingerprint,
            "result_rows": {name: len(records) for name, records in rows.items()},
            "result_sha256": hashes,
        })
        try:
            staged.rename(output)
        except OSError:
            if not _matching_publication(output, fingerprint):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="Directory for resumable checkpoints")
    parser.add_argument("--profile", choices=SWEEP_PROFILES,
                        help="Named profile in qft_sweep_grid.py (default: published grid)")
    parser.add_argument("--output", type=Path,
                        help="New directory for final results (defaults to results/ inside the checkpoint plan)")
    parser.add_argument("--gate-baseline", type=Path,
                        help="Saved hardware assignment-count export")
    parser.add_argument("--target-false-alarm", type=float,
                        help="Target noise-only probability of any alarm")
    parser.add_argument("--workers", default=4, type=int, help="Parallel calibration groups")
    parser.add_argument("--hours", default=24.0, type=float,
                        help="Local time limit checked between settings (default: 24)")
    parser.add_argument("--pilot", action="store_true",
                        help=f"Time and verify {PILOT_TRIALS}-trial paired runs only")
    args = parser.parse_args()
    if args.workers < 1 or not isfinite(args.hours) or args.hours <= 0:
        parser.error("--workers and --hours must be positive and finite")
    work = args.work_dir.resolve()
    if work.is_relative_to(PUBLISHED_RESULTS.resolve()):
        parser.error("--work-dir must be outside the published results directory")
    if args.output is not None and args.output.resolve().is_relative_to(PUBLISHED_RESULTS.resolve()):
        parser.error("--output must be outside the published results directory")

    profile = SWEEP_PROFILES.get(args.profile, {})
    baseline_path = args.gate_baseline or (ROOT / profile.get("gate_baseline", BASELINE))
    target = (profile.get("target_false_alarm", scoring.TARGET_FALSE_ALARM)
              if args.target_false_alarm is None else args.target_false_alarm)
    if not 0 < target < 1:
        parser.error("--target-false-alarm must be between zero and one")

    try:
        settings = build_settings(args.profile)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid sweep settings: {error}")
    readout, baseline = load_gate_baseline(baseline_path)
    if baseline["source"] != "hardware":
        parser.error("--gate-baseline must be a hardware export")
    groups = group_settings(settings)
    work.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(settings, readout, baseline, baseline_path=baseline_path,
                         target_false_alarm=target)
    if args.profile:
        manifest["profile"] = args.profile
    plan_fingerprint = _plan_fingerprint(manifest)
    run_dir = (work / plan_fingerprint[:16]).resolve()
    if run_dir.is_relative_to(PUBLISHED_RESULTS.resolve()):
        parser.error("Checkpoint plan must be outside the published results directory")
    run_dir.mkdir(exist_ok=True)
    pilot_path = run_dir / f"pilot-{args.workers}-workers.json"
    if args.pilot:
        pilot_started = monotonic()
        timings = {}
        for name, measured in _run_jobs(groups, args.workers, _pilot_group, readout):
            timings[name] = measured
            print(f"Pilot {name} finished in {measured['attack_seconds']:.2f}s for {PILOT_TRIALS} paired paths",
                  flush=True)
        # Group timings are measured with the same concurrency as the sweep.
        worker_seconds = [0.0] * args.workers
        for measured in sorted(timings.values(), key=lambda t: t["estimated_group_seconds"], reverse=True):
            worker_seconds[np.argmin(worker_seconds)] += measured["estimated_group_seconds"]
        estimated = max(worker_seconds) * 1.5
        _final_write(pilot_path, {"groups": timings, "fingerprint": plan_fingerprint,
                                 "workers": args.workers, "seconds": monotonic() - pilot_started,
                                 "estimated_hours": estimated / 3_600})
        print(f"Estimated full-run time {estimated / 3_600:.2f} hours", flush=True)
        return

    if not pilot_path.exists():
        parser.error("Run --pilot first with the same sweep inputs, --workers, and --work-dir")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if pilot["fingerprint"] != plan_fingerprint or pilot.get("workers") != args.workers:
        parser.error("Sweep inputs or worker count changed since the timing pilot. Rerun --pilot.")
    output = (args.output or run_dir / "results").resolve()
    if output.is_relative_to(PUBLISHED_RESULTS.resolve()):
        parser.error("Results must be outside the published results directory")
    if output.exists():
        if not _matching_publication(output, plan_fingerprint):
            parser.error(f"Output already exists. Choose a new directory: {output}")
        print(f"Results already saved to {output}", flush=True)
        return
    start = monotonic()
    done = 0
    for name, counts in _run_jobs(groups, args.workers, _group_run, readout, run_dir,
                                  start + args.hours * 3_600, target):
        print(f"{name} finished {counts[0]}/{counts[1]} settings", flush=True)
        done += counts[0]
    if done != len(settings):
        raise SystemExit(f"Completed {done}/{len(settings)} settings. Resume using the same --work-dir.")
    _compile_outputs(settings, run_dir, output, manifest)
    print(f"Finished {done} paired settings in {(monotonic() - start) / 60:.1f} minutes", flush=True)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
