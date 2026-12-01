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
from os import getpid
from pathlib import Path
from platform import python_version
from time import monotonic

import numpy as np
import pandas as pd
import scipy

from .qft_exchange import RECOVERY_CONFIDENCE, simulate_paired_paths
from .qft_study import load_gate_baseline
from . import qft_sweep_scoring as scoring
from .qft_sweep_grid import MODES, PUBLISHED_RESULTS, SWEEP_PROFILES, build_settings


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results/gate_baseline_hardware.json"
OUTPUT = PUBLISHED_RESULTS
MAIN_SEED = 20261122
CONFIRMATION_SEED = 20261123
ATTACK_TRIALS = 1_024
CONFIRMATION_TRIALS = 10_240
HOLDOUT_TRIALS = 4_096
PILOT_TRIALS = 256
PROPOSAL_FITS = (1_000, 10_000)
EXTENSION_FITS = (4_096,)


def _stable_seed(seed, name, purpose):
    digest = sha256(f"{name}/{purpose}".encode()).digest()[:16]
    words = np.frombuffer(digest, dtype="<u4")
    return np.random.SeedSequence([seed, *map(int, words)])


def _paths(setting, name, purpose, trials, readout, *, attack=False, seed=MAIN_SEED):
    physical_seed, ideal_seed, hardware_seed = _stable_seed(seed, name, purpose).spawn(3)
    modes = dict(zip(MODES, ((0.0, 0.0), readout)))
    endpoint_rngs = dict(zip(MODES, map(np.random.default_rng, (ideal_seed, hardware_seed))))
    simulated = simulate_paired_paths(
        np.random.default_rng(physical_seed), endpoint_modes=modes, endpoint_rngs=endpoint_rngs,
        trials=trials, qubits=setting.block_qubits, q_z=setting.q_z, q_x=setting.q_x,
        attempts=setting.attempts, include_prepared_state=True, include_posterior=attack,
        include_bit_posterior=False, balanced_secrets=attack,
        include_check_increments=setting.study == "proposal",
        intercept_probability=setting.intercept_probability if attack else 0.0,
        eve_z_probabilities=setting.eve_z_probabilities if attack else (),
        redraw_probability=setting.redraw_probability if attack else 1.0,
    )
    # Eve's decision depends only on the shared transcript through each complete attempt.
    if attack:
        declaration, guess = scoring.recovery_declarations(
            simulated[MODES[0]]["posterior"], setting.attempts,
        )
    else:
        declaration = np.full(trials, setting.attempts + 1)
        guess = np.full(trials, -1)
    for paths in simulated.values():
        paths.pop("posterior", None)
        paths["declaration"] = declaration
        paths["guess"] = guess
        if setting.study == "proposal":
            for name, increments in (
                ("check_errors", "check_error_increments"),
                ("joint_score", "joint_score_increments"),
                ("prepared_state_score", "prepared_state_score_increments"),
            ):
                paths[name] = paths.pop(increments)
    return simulated


def _attack_paths(setting, readout):
    screen = _paths(setting, setting.setting_id, "attack", ATTACK_TRIALS, readout, attack=True)
    yield "screen", screen
    if not setting.confirmation:
        return
    # Each batch contributes the same number of paths for all sixteen keys.
    batches = [screen]
    for batch in range((CONFIRMATION_TRIALS - ATTACK_TRIALS) // ATTACK_TRIALS):
        batches.append(_paths(setting, setting.setting_id, f"confirm-{batch}", ATTACK_TRIALS,
                              readout, attack=True, seed=CONFIRMATION_SEED))
    yield "combined", {
        mode: {name: np.concatenate([batch[mode][name] for batch in batches])
               for name in screen[mode]}
        for mode in MODES
    }


def _group_key(setting):
    return ("proposal" if setting.study == "proposal" else "attempts",
            setting.block_qubits, setting.attempts, setting.q_z, setting.q_x)


def _name_for_group(group):
    return ":".join(map(str, group))


def _final_write(path, content):
    temporary = path.with_suffix(f"{path.suffix}.{getpid()}.tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8") as target:
            json.dump(content, target, separators=(",", ":"), allow_nan=False)
    else:
        temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _group_settings(settings):
    groups = {}
    for setting in settings:
        groups.setdefault(_group_key(setting), []).append(setting)
    return groups


def _group_settings_largest_first(groups):
    # Start the expensive cohorts early to limit the long tail of the job pool.
    return sorted(groups.items(), key=lambda item: (
        item[0][1] >= 8, len(item[1]) * item[0][1] * item[0][2],
    ), reverse=True)


def _run_jobs(groups, workers, function, *shared):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, group, settings, *shared): group
                   for group, settings in _group_settings_largest_first(groups)}
        for future in as_completed(futures):
            yield futures[future], future.result()


def _pilot_group(group, settings, readout):
    setting = max(settings, key=lambda s: (
        s.eve_count, s.redraw_probability < 1, s.intercept_probability,
    ))
    name = _name_for_group(group)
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
    fit_sizes = PROPOSAL_FITS if group[0] == "proposal" else EXTENSION_FITS
    total_fit_paths = sum(fit_sizes) + HOLDOUT_TRIALS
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
    compare_reset = setting.study in ("stress", "mixed")
    replays = {
        size: {mode: scoring.replay(data[mode], rules[mode], schedules, ties, collect_reset=compare_reset)
               for mode in MODES}
        for size, rules in fit_plans.items()
    }
    return schedules, replays


def _score_attack(setting, paths, fit_plans, holdout):
    schedules, evaluated = _replay(setting, setting.setting_id, "attack", paths, fit_plans)
    output = {name: [] for name in ("summary", "paired", "by_secret")}
    for size, replays in evaluated.items():
        events = {}
        for mode in MODES:
            rows, events[mode] = scoring.summarize_mode(
                setting, mode, size, schedules, holdout[size][mode], paths[mode], replays[mode],
            )
            output["summary"].extend(rows)
            if size == max(fit_plans):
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
    source_files = ("qft_exchange.py", "qft_study.py", "qft_sweep_grid.py")
    directory = Path(__file__).parent
    baseline_path = baseline_path.resolve()
    baseline_name = (baseline_path.relative_to(ROOT) if baseline_path.is_relative_to(ROOT)
                     else baseline_path.name)
    confirmations = sum(setting.confirmation for setting in settings)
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
            "file": str(baseline_name), "sha256": sha256(baseline_path.read_bytes()).hexdigest(),
            "backend": baseline["backend"], "job_id": baseline["job_id"],
            "saved_at": baseline["saved_at"], "physical_qubit": baseline["physical_qubit"],
            "assignment_counts": {str(bit): [baseline[f"errors_{bit}"], baseline[f"shots_{bit}"]]
                                  for bit in (0, 1)},
            "assignment_probabilities_p01_p10": readout,
        },
        "versions": {"python": python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__},
        "source_sha256": {name: sha256((directory / name).read_bytes()).hexdigest()
                          for name in source_files},
        "calibration_groups": len(_group_settings(settings)),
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
                         f"trials for {confirmations} prespecified settings"),
        },
        "settings": [scoring.setting_fields(setting, compact=False) for setting in settings],
    }


def _group_run(group, settings, readout, work, deadline, target_false_alarm):
    missing = [setting for setting in settings if not (work / f"{setting.setting_id}.json.gz").exists()]
    if not missing or monotonic() >= deadline:
        return len(settings) - len(missing), len(settings)
    name = _name_for_group(group)
    reference = settings[0]
    fit_sizes = PROPOSAL_FITS if group[0] == "proposal" else EXTENSION_FITS
    fit_plans = {}
    for size in fit_sizes:
        data = _paths(reference, name, f"fit-{size}", size, readout)
        fit_plans[size] = _fit(reference, name, size, data, target_false_alarm=target_false_alarm)
    del data
    noise = _paths(reference, name, "holdout", HOLDOUT_TRIALS, readout)
    _, holdout = _replay(reference, name, "holdout", noise, fit_plans)
    del noise
    done = len(settings) - len(missing)
    for setting in missing:
        if monotonic() >= deadline:
            break
        result = {name: [] for name in ("summary", "paired", "by_secret")}
        for cohort, trial_paths in _attack_paths(setting, readout):
            scored = _score_attack(setting, trial_paths, fit_plans, holdout)
            for name, rows in scored.items():
                result[name].extend({**row, "cohort": cohort} for row in rows)
        _final_write(work / f"{setting.setting_id}.json.gz", result)
        done += 1
    return done, len(settings)


def _compile_outputs(settings, work, output, manifest):
    output.mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name in ("summary", "paired", "by_secret")}
    for setting in settings:
        with gzip.open(work / f"{setting.setting_id}.json.gz", "rt", encoding="utf-8") as artifact:
            cell = json.load(artifact)
        for name, entries in cell.items():
            rows[name].extend(entries)
    for name, records in rows.items():
        filename = output / f"{name}.csv.gz"
        temporary = filename.with_suffix(".gz.tmp")
        pd.DataFrame.from_records(records).to_csv(
            temporary, index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.10g",
        )
        temporary.replace(filename)
    _final_write(output / "manifest.json", {**manifest, "result_rows": {k: len(v) for k, v in rows.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="Directory for resumable checkpoints")
    parser.add_argument("--profile", choices=SWEEP_PROFILES,
                        help="Named profile in qft_sweep_grid.py (default: published grid)")
    parser.add_argument("--output", type=Path,
                        help="Directory for final results (custom settings default to the checkpoint directory)")
    parser.add_argument("--gate-baseline", type=Path,
                        help="Saved hardware assignment-count export")
    parser.add_argument("--target-false-alarm", type=float,
                        help="Target noise-only probability of any alarm")
    parser.add_argument("--workers", default=4, type=int, help="Parallel calibration groups")
    parser.add_argument("--hours", default=24.0, type=float, help="Local run budget after the pilot")
    parser.add_argument("--pilot", action="store_true",
                        help=f"Time and verify {PILOT_TRIALS}-trial paired runs only")
    args = parser.parse_args()
    if args.workers < 1 or args.hours <= 0:
        parser.error("--workers and --hours must be positive")

    profile = SWEEP_PROFILES.get(args.profile, {})
    baseline_path = args.gate_baseline or (ROOT / profile.get("gate_baseline", BASELINE))
    target = args.target_false_alarm
    if target is None:
        target = profile.get("target_false_alarm", scoring.TARGET_FALSE_ALARM)
    if not 0 < target < 1:
        parser.error("--target-false-alarm must be between zero and one")

    try:
        settings = build_settings(args.profile)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(f"Invalid sweep settings: {error}")
    readout, baseline = load_gate_baseline(baseline_path)
    if baseline["source"] != "hardware":
        parser.error("--gate-baseline must be a hardware export")
    groups = _group_settings(settings)
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(settings, readout, baseline, baseline_path=baseline_path,
                         target_false_alarm=target)
    if args.profile:
        manifest["profile"] = args.profile
    plan_fingerprint = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if args.pilot:
        pilot_started = monotonic()
        timings = {}
        for group, measured in _run_jobs(groups, args.workers, _pilot_group, readout):
            name = _name_for_group(group)
            timings[name] = measured
            print(f"Pilot {name} finished in {measured['attack_seconds']:.2f}s for {PILOT_TRIALS} paired paths",
                  flush=True)
        # Group timings are measured with the same concurrency as the sweep.
        worker_seconds = [0.0] * args.workers
        for measured in sorted(timings.values(), key=lambda t: t["estimated_group_seconds"], reverse=True):
            earliest = int(np.argmin(worker_seconds))
            worker_seconds[earliest] += measured["estimated_group_seconds"]
        estimated = max(worker_seconds) * 1.5
        _final_write(work / "pilot.json", {"groups": timings, "fingerprint": plan_fingerprint,
                                          "seconds": monotonic() - pilot_started,
                                          "conservative_estimated_hours": estimated / 3_600})
        print(f"Conservative estimate {estimated / 3_600:.2f} hours", flush=True)
        return

    pilot_path = work / "pilot.json"
    if not pilot_path.exists():
        parser.error("Run --pilot first with the same --work-dir")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if pilot["fingerprint"] != plan_fingerprint:
        parser.error("Sweep inputs changed since the timing pilot. Rerun --pilot.")
    if pilot["conservative_estimated_hours"] > args.hours:
        parser.error("Conservative runtime estimate exceeds the requested time budget")
    for name in ("qft_sweep.py", "qft_sweep_scoring.py"):
        manifest["source_sha256"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    plan_fingerprint = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    run_dir = work / plan_fingerprint[:16]
    run_dir.mkdir(exist_ok=True)
    using_default_inputs = (
        args.profile is None and baseline_path.resolve() == BASELINE
        and target == scoring.TARGET_FALSE_ALARM
    )
    output = args.output or (OUTPUT if using_default_inputs else run_dir / "results")
    start = monotonic()
    done = 0
    for group, counts in _run_jobs(groups, args.workers, _group_run, readout, run_dir,
                                   start + args.hours * 3_600, target):
        print(f"{_name_for_group(group)} finished {counts[0]}/{counts[1]} settings", flush=True)
        done += counts[0]
    if done != len(settings):
        raise SystemExit(f"Completed {done}/{len(settings)} settings. Resume using the same --work-dir.")
    _compile_outputs(settings, run_dir, output, manifest)
    print(f"Finished {done} paired settings in {(monotonic() - start) / 60:.1f} minutes", flush=True)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
