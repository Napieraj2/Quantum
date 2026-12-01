#!/usr/bin/env python3
"""Plot the proposal detector comparison from the saved QFT readout sweep."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qft-mpl"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qft_readout_sweep"
MAIN = "attempt_25_50_100"
DETECTORS = (
    "Pooled check errors", "Joint-check surprisal", "Prepared-state check errors",
)
SHORT = dict(zip(DETECTORS, ("Pooled errors", "Joint surprisal", "Prepared-state errors")))
COLORS = dict(zip(DETECTORS, ("#176B87", "#BD501F", "#2F7556")))
MODES = ("ideal", "hardware_informed")
MODE_MARKER = {"ideal": "o", "hardware_informed": "s"}
MODE_COLORS = ("#56616B", "#176B87")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    return parser.parse_args()


def load_tables(folder):
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"missing sweep manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = {name: pd.read_csv(folder / f"{name}.csv.gz")
              for name in ("summary", "paired")}
    required = {
        "summary": {"study", "attempts", "fit_trials", "cohort", "mode", "detector",
                    "schedule", "policy", "trials", "noise_trials", "noise_alarm_count",
                    "retained_check_budget", "correct_recovery", "setting_id",
                    "block_qubits", "q_z", "q_x", "noise_name",
                    "intercept_probability", "redraw_probability"},
        "paired": {"study", "attempts", "fit_trials", "cohort", "detector", "schedule",
                   "policy", "trials", "correct_recovery_ideal_only",
                   "correct_recovery_hardware_only", "setting_id"},
    }
    for name, frame in tables.items():
        missing = required[name] - set(frame)
        if missing:
            raise ValueError(f"{name}.csv.gz missing columns: {sorted(missing)}")
    if "any_alarm_target" not in manifest or "backend" not in manifest.get("baseline", {}):
        raise ValueError("manifest must record any_alarm_target and baseline.backend")
    return tables["summary"], tables["paired"], manifest


def pick(frame, studies, attempts=None, fit=None, cohort=None, schedule=MAIN, policy="reject"):
    studies = (studies,) if isinstance(studies, str) else studies
    keep = frame.study.isin(studies)
    for column, value in (("attempts", attempts), ("fit_trials", fit), ("cohort", cohort),
                          ("schedule", schedule), ("policy", policy)):
        if value is not None:
            keep &= frame[column].eq(value)
    return frame.loc[keep].copy()


def backend_labels(manifest):
    backend = str(manifest["baseline"]["backend"])
    words = backend.removeprefix("ibm_").replace("_", " ")
    short = words.title()
    return short, {"ideal": "Ideal assignment",
                   "hardware_informed": f"{short}-informed assignment"}


def one_value(frame, column):
    values = frame[column].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"projection requires one {column}, found {list(values)}")
    return values[0]


def matched_paired(summary, paired):
    setting_ids = set(summary.setting_id.unique())
    paired = paired[paired.setting_id.isin(setting_ids)].copy()
    if set(paired.setting_id.unique()) != setting_ids:
        raise ValueError("summary and paired projections do not contain the same setting IDs")
    return paired


def latest_fit(frame):
    return frame[frame.fit_trials == frame.fit_trials.max()]


def count_word(value):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}.get(
                int(value), f"{int(value)}")


def wilson(events, trials):
    events, trials = np.asarray(events, float), np.asarray(trials, float)
    p, z = events / trials, 1.959963984540054
    center = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / (1 + z*z/trials)
    return (np.minimum(np.clip(center - radius, 0, 1), p),
            np.maximum(np.clip(center + radius, 0, 1), p))


def rates(frame, groups, event):
    result = frame.groupby(groups, as_index=False).agg(
        events=(event, "sum"), total=("trials", "sum"), cells=(event, "size"),
        nonzero=(event, lambda values: int((values > 0).sum())))
    result["rate"] = result.events / result.total
    result["lo"], result["hi"] = wilson(result.events, result.total)
    return result


def percent(axis, maximum):
    decimals = 3 if maximum < .001 else 2 if maximum < .01 else 1 if maximum < .1 else 0
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=decimals))


def save(fig, folder, name):
    path = folder / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def proposal_figure(summary, paired, out, manifest):
    projection = pick(summary, "proposal", cohort="screen")
    if projection.empty:
        raise ValueError("proposal endpoint rows are missing")
    attempts = projection.attempts.max()
    data = latest_fit(projection[projection.attempts == attempts])
    fit = one_value(data, "fit_trials")
    paired = matched_paired(data, pick(paired, "proposal", attempts, fit, "screen"))
    backend, mode_label = backend_labels(manifest)
    target = float(manifest["any_alarm_target"])
    table = rates(data, ["detector", "mode", "intercept_probability"], "correct_recovery")
    pair = paired.groupby(["detector", "intercept_probability"], as_index=False).agg(
        trials=("trials", "sum"), ideal=("correct_recovery_ideal_only", "sum"),
        fez=("correct_recovery_hardware_only", "sum"))
    pair["delta"] = (pair.fez - pair.ideal) / pair.trials
    fs = sorted(table.intercept_probability.unique())
    x = np.arange(len(fs))
    fig = plt.figure(figsize=(11.5, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.45, 1))
    tops = [fig.add_subplot(grid[0, i]) for i in range(3)]
    paired_axis, false_axis = fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2])
    upper = table.hi.max()
    for axis, detector in zip(tops, DETECTORS):
        block = table[table.detector == detector]
        for mode, offset, color in zip(MODES, (-.06, .06), MODE_COLORS):
            rows = block[block["mode"] == mode].set_index("intercept_probability").reindex(fs)
            y = rows.rate.to_numpy()
            axis.errorbar(x + offset, y, yerr=[y-rows.lo, rows.hi-y], fmt=MODE_MARKER[mode],
                          color=color, capsize=2, label=mode_label[mode])
            for xx, yy, count in zip(x + offset, y, rows.events):
                axis.annotate(f"{int(count)}", (xx, yy), xytext=(0, 5 if offset > 0 else 14),
                              textcoords="offset points", ha="center", va="bottom", fontsize=7, color=color)
        nz = [f"{('Ideal' if m == 'ideal' else backend)} {int(block[block['mode']==m].nonzero.sum())}/"
              f"{int(block[block['mode']==m].cells.sum())}" for m in MODES]
        axis.set(xticks=x, xticklabels=[f"{100*f:g}%" for f in fs],
                 xlabel="Per-Eve interception probability", ylim=(0, upper*1.25))
        axis.set_title(f"{SHORT[detector]}\nSettings with recovery · {' · '.join(nz)}", fontsize=9.5)
        percent(axis, maximum=upper)
    tops[0].set_ylabel("Correct recovery / attacked trials")
    tops[0].legend(loc="upper left", fontsize=7)
    for detector in DETECTORS:
        rows = pair[pair.detector == detector].set_index("intercept_probability").reindex(fs)
        paired_axis.plot(x, rows.delta, "o-", color=COLORS[detector], label=SHORT[detector])
        for xx, yy, a, b in zip(x, rows.delta, rows.ideal, rows.fez):
            if a or b:
                paired_axis.annotate(f"{int(a)} | {int(b)}", (xx, yy), xytext=(0, 5),
                                     textcoords="offset points", ha="center", fontsize=7)
    paired_axis.axhline(0, color="#56616B", lw=.8)
    paired_axis.set(title=f"Paired recoveries · ideal-only | {backend}-only",
                    ylabel=f"({backend}-only − ideal-only) / trials", xticks=x,
                    xticklabels=[f"{100*f:g}%" for f in fs], xlabel="Per-Eve interception probability")
    percent(paired_axis, maximum=max(abs(pair.delta).max(), 1e-6))
    paired_axis.legend(ncol=3, fontsize=7)
    calibration_keys = ["block_qubits", "attempts", "q_z", "q_x", "detector", "mode",
                        "schedule", "policy", "retained_check_budget", "fit_trials",
                        "noise_trials", "noise_alarm_count"]
    calibration = data.drop_duplicates(calibration_keys).copy()
    calibration["false_alarm"] = calibration.noise_alarm_count / calibration.noise_trials
    for i, detector in enumerate(DETECTORS):
        for mode, offset, color in zip(MODES, (-.10, .10), MODE_COLORS):
            values = calibration[(calibration.detector == detector)
                                 & (calibration["mode"] == mode)].false_alarm
            false_axis.vlines(i+offset, values.min(), values.max(), color=color, lw=2)
            false_axis.plot(i+offset, values.median(), MODE_MARKER[mode], color=color)
    false_axis.axhline(target, color="#BD501F", ls="--", lw=1,
                       label=f"{100*target:g}% target")
    false_axis.set(title="Held-out false-alarm range\nunique calibration groups",
                   xticks=range(3), xticklabels=("Pooled", "Joint", "Prepared"),
                   ylabel="Any alarm / null trials",
                   ylim=(0, max(1.4 * target, 1.15 * calibration.false_alarm.max())))
    false_axis.tick_params(axis="x", rotation=20)
    percent(false_axis, maximum=max(1.6 * target, calibration.false_alarm.max()))
    false_axis.legend(fontsize=7)
    profile_count = len(data[["noise_name", "q_z", "q_x"]].drop_duplicates())
    redraws = ", ".join(f"{value:g}" for value in sorted(data.redraw_probability.unique()))
    caption = (f"Screening cohort only · full {attempts:g}-attempt schedule · {fit:,.0f}-path fit · "
               f"reject on alarm · all {count_word(profile_count)} noise profiles and λ = {redraws}.\n"
               "Top bars show 95% Wilson intervals for the grid's pooled shares. "
               f"{backend}-informed uses the saved readout errors in simulation.")
    fig.suptitle("Recovery and false alarms across the proposal grid",
                 fontsize=14, weight="bold", y=1.02)
    fig.text(.5, -.02, caption, ha="center", fontsize=8)
    return save(fig, out, "proposal_recovery_readout.png")


def main():
    args = parse_args()
    summary, paired, manifest = load_tables(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .3, "figure.facecolor": "white"})
    print(proposal_figure(summary, paired, args.output_dir, manifest))


if __name__ == "__main__":
    main()
