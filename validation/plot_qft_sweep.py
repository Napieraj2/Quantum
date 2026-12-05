#!/usr/bin/env python3
"""Plot the proposal detector comparison from the saved QFT readout sweep."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qft-mpl"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from quantum_study.alarm_statistics import wilson_interval  # noqa: E402

RESULTS = ROOT / "results" / "qft_readout_sweep"
MAIN = "attempt_25_50_100"
FIGURE_NAME = "proposal_recovery_readout.png"
DETECTORS = (
    "Pooled check errors", "Joint-check surprisal", "Prepared-state check errors",
)
SHORT = dict(zip(DETECTORS, ("Pooled errors", "Joint surprisal", "Prepared-state errors")))
COLORS = dict(zip(DETECTORS, ("#176B87", "#BD501F", "#2F7556")))
MODE_STYLES = (("ideal", "o", "#56616B"), ("hardware_informed", "s", "#176B87"))
MATCH_FIELDS = [
    "trials", "retained_check_budget", "block_qubits", "q_z", "q_x", "noise_name",
    "intercept_probability", "redraw_probability", "eve_count", "eve_z_probabilities", "confirmation",
]
RECOVERY_FIELDS = [
    f"correct_recovery_{category}" for category in ("both", "ideal_only", "hardware_only", "neither")
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-layout", action="store_true",
                        help="Omit the readout discordance panel and use a compact print layout")
    return parser.parse_args()


def load_tables(folder):
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"missing sweep manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tables = {}
    for name in ("summary", "paired"):
        path = folder / f"{name}.csv.gz"
        if "result_sha256" in manifest and (
            manifest["result_sha256"].get(name) != sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"{path.name} does not match the published generation")
        table = pd.read_csv(path)
        if "result_rows" in manifest and manifest["result_rows"].get(name) != len(table):
            raise ValueError(f"{path.name} does not match the manifest row count")
        tables[name] = table
    common = {"study", "attempts", "fit_trials", "cohort", "detector", "schedule",
              "policy", "setting_id", *MATCH_FIELDS}
    required = {
        "summary": common | {"mode", "noise_trials", "noise_alarm_count", "correct_recovery"},
        "paired": common | set(RECOVERY_FIELDS),
    }
    for name, frame in tables.items():
        missing = required[name] - set(frame)
        if missing:
            raise ValueError(f"{name}.csv.gz missing columns: {sorted(missing)}")
    if "any_alarm_target" not in manifest or "backend" not in manifest.get("baseline", {}):
        raise ValueError("manifest must record any_alarm_target and baseline.backend")
    return tables["summary"], tables["paired"], manifest


def proposal_rows(frame):
    return frame[frame.study.eq("proposal") & frame.cohort.eq("screen")
                 & frame.schedule.eq(MAIN) & frame.policy.eq("reject")]


def backend_labels(manifest):
    backend = str(manifest["baseline"]["backend"])
    words = backend.removeprefix("ibm_").replace("_", " ")
    short = words.title()
    return short, {"ideal": "Ideal assignment",
                   "hardware_informed": f"{short}-informed assignment"}


def _align(frame, expected, label):
    indexed = frame.set_index(expected.names)
    if (len(indexed) != len(expected) or not indexed.index.is_unique
            or len(indexed.index.difference(expected))):
        raise ValueError(f"{label} requires exactly one row per expected setting and detector")
    return indexed.reindex(expected)


def _counts(frame, event_columns, trial_column):
    totals = frame[trial_column].to_numpy(dtype=float)
    events = frame[event_columns].to_numpy(dtype=float)
    if (
        not np.isfinite(totals).all() or not np.isfinite(events).all()
        or (totals <= 0).any() or (totals != np.floor(totals)).any()
        or (events < 0).any() or (events > totals[:, None]).any()
        or (events != np.floor(events)).any()
    ):
        raise ValueError(f"{event_columns} must be nonnegative whole counts within {trial_column}")


def proposal_comparison(summary, paired):
    data = proposal_rows(summary)
    if data.empty:
        raise ValueError("proposal endpoint rows are missing")
    attempts = data.attempts.max()
    data = data[data.attempts.eq(attempts)]
    fit = data.fit_trials.max()
    if pd.isna(fit):
        raise ValueError("projection requires one fit_trials, found []")
    data = data[data.fit_trials.eq(fit)]
    paired = proposal_rows(paired)
    paired = paired[paired.attempts.eq(attempts) & paired.fit_trials.eq(fit)]
    modes = [mode for mode, _, _ in MODE_STYLES]
    if set(data["mode"]) != set(modes):
        raise ValueError("proposal endpoint rows must cover both readout modes")
    expected = pd.MultiIndex.from_product(
        [data.setting_id.unique(), DETECTORS], names=["setting_id", "detector"],
    )
    pairs = _align(paired, expected, "paired projection")
    _counts(pairs, RECOVERY_FIELDS, "trials")
    if not pairs[RECOVERY_FIELDS].sum(axis=1).eq(pairs["trials"]).all():
        raise ValueError("paired recovery counts do not sum to trials")
    for mode, suffix in zip(modes, ("ideal_only", "hardware_only")):
        endpoint = _align(data[data["mode"].eq(mode)], expected, mode)
        _counts(endpoint, ["correct_recovery"], "trials")
        _counts(endpoint, ["noise_alarm_count"], "noise_trials")
        if not endpoint[MATCH_FIELDS].equals(pairs[MATCH_FIELDS]):
            raise ValueError(f"summary and paired setting fields differ for {mode}")
        recovered = pairs["correct_recovery_both"] + pairs[f"correct_recovery_{suffix}"]
        if not endpoint["correct_recovery"].eq(recovered).all():
            raise ValueError(f"summary and paired recovery counts differ for {mode}")
    return data, paired, attempts, fit


def count_word(value):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}.get(
                int(value), f"{int(value)}")


def wilson(events, trials):
    events, trials = np.asarray(events, float), np.asarray(trials, float)
    rate = events / trials
    lower, upper = wilson_interval(events, trials)
    # Error bars must enclose the plotted rate, including at zero and one.
    return np.minimum(lower, rate), np.maximum(upper, rate)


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


def proposal_figure(summary, paired, out, manifest, *, report_layout=False):
    data, paired, attempts, fit = proposal_comparison(summary, paired)
    backend, mode_label = backend_labels(manifest)
    target = float(manifest["any_alarm_target"])
    table = rates(data, ["detector", "mode", "intercept_probability"], "correct_recovery")
    fs = sorted(table.intercept_probability.unique())
    x = np.arange(len(fs))
    intercept_axis = dict(xticks=x, xticklabels=[f"{100*f:g}%" for f in fs],
                          xlabel="Per-Eve interception probability")
    fig = plt.figure(figsize=(8.5, 4.9) if report_layout else (11.5, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.45, 1))
    tops = [fig.add_subplot(grid[0, i]) for i in range(3)]
    false_axis = fig.add_subplot(grid[1, :] if report_layout else grid[1, 2])
    upper = table.hi.max()
    for column, (axis, detector) in enumerate(zip(tops, DETECTORS)):
        block = table[table.detector == detector]
        nz = []
        for (mode, marker, color), offset in zip(MODE_STYLES, (-.06, .06)):
            rows = block[block["mode"] == mode].set_index("intercept_probability").reindex(fs)
            y = rows.rate.to_numpy()
            axis.errorbar(x + offset, y, yerr=[y-rows.lo, rows.hi-y], fmt=marker,
                          color=color, capsize=2, label=mode_label[mode])
            for xx, yy, count in zip(x + offset, y, rows.events):
                axis.annotate(f"{int(count)}", (xx, yy), xytext=(0, 5 if offset > 0 else 14),
                              textcoords="offset points", ha="center", va="bottom", fontsize=7, color=color)
            endpoint = "Ideal" if mode == "ideal" else backend
            nz.append(f"{endpoint} {int(rows.nonzero.sum())}/{int(rows.cells.sum())}")
        axis.set(**intercept_axis, ylim=(0, upper*1.25))
        if report_layout:
            axis.set_title(f"{SHORT[detector]}\n{' · '.join(nz)}", fontsize=9.5)
            if column != 1:
                axis.set_xlabel("")
            axis.tick_params(labelleft=column == 0)
        else:
            axis.set_title(f"{SHORT[detector]}\nSettings with recovery · {' · '.join(nz)}", fontsize=9.5)
        percent(axis, maximum=upper)
    tops[0].set_ylabel("Correct recovery (%)" if report_layout else "Correct recovery / attacked trials")
    tops[0].legend(loc="upper left", fontsize=7)
    if not report_layout:
        _plot_readout_pairs(fig.add_subplot(grid[1, :2]), paired, backend, x, fs, intercept_axis)
    calibration_keys = ["block_qubits", "attempts", "q_z", "q_x", "detector", "mode",
                        "schedule", "policy", "retained_check_budget", "fit_trials"]
    replicas = data.groupby(calibration_keys, dropna=False)[["noise_trials", "noise_alarm_count"]]
    if (replicas.nunique() > 1).any(axis=None):
        raise ValueError("held-out counts differ within a shared calibration group")
    calibration = data.drop_duplicates(calibration_keys).copy()
    calibration["false_alarm"] = calibration.noise_alarm_count / calibration.noise_trials
    for i, detector in enumerate(DETECTORS):
        for (mode, marker, color), offset in zip(MODE_STYLES, (-.10, .10)):
            values = calibration[(calibration.detector == detector)
                                 & (calibration["mode"] == mode)].false_alarm
            false_axis.vlines(i+offset, values.min(), values.max(), color=color, lw=2)
            false_axis.plot(i+offset, values.median(), marker, color=color)
    false_axis.axhline(target, color="#BD501F", ls="--", lw=1,
                       label=f"{100*target:g}% target")
    false_axis.set(title=("Held-out false alarms across calibration groups" if report_layout
                         else "Held-out false-alarm range\nunique calibration groups"),
                   xticks=range(3), xticklabels=("Pooled", "Joint", "Prepared"),
                   ylabel="Any alarm / null trials",
                   ylim=(0, max(1.4 * target, 1.15 * calibration.false_alarm.max())))
    if not report_layout:
        false_axis.tick_params(axis="x", rotation=20)
    percent(false_axis, maximum=max(1.6 * target, calibration.false_alarm.max()))
    false_axis.legend(fontsize=7)
    if not report_layout:
        profile_count = len(data[["noise_name", "q_z", "q_x"]].drop_duplicates())
        redraws = ", ".join(f"{value:g}" for value in sorted(data.redraw_probability.unique()))
        caption = (f"Screening cohort only · full {attempts:g}-attempt schedule · {fit:,.0f}-path fit · "
                   f"reject on alarm · all {count_word(profile_count)} noise profiles and λ = {redraws}.\n"
                   "Top bars show 95% Wilson intervals for pooled shares, conditional on the fitted "
                   f"rules. {backend}-informed uses the saved readout errors in simulation.")
        fig.suptitle("Recovery and false alarms across the proposal grid",
                     fontsize=14, weight="bold", y=1.02)
        fig.text(.5, -.02, caption, ha="center", fontsize=8)
    path = out / FIGURE_NAME
    fig.savefig(path, dpi=250 if report_layout else 180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _plot_readout_pairs(axis, paired, backend, x, fs, intercept_axis):
    pair = paired.groupby(["detector", "intercept_probability"], as_index=False).agg(
        trials=("trials", "sum"), ideal=("correct_recovery_ideal_only", "sum"),
        informed=("correct_recovery_hardware_only", "sum"),
    )
    pair["delta"] = (pair.informed - pair.ideal) / pair.trials
    for detector in DETECTORS:
        rows = pair[pair.detector == detector].set_index("intercept_probability").reindex(fs)
        axis.plot(x, rows.delta, "o-", color=COLORS[detector], label=SHORT[detector])
        for xx, yy, a, b in zip(x, rows.delta, rows.ideal, rows.informed):
            if a or b:
                axis.annotate(f"{int(a)} | {int(b)}", (xx, yy), xytext=(0, 5),
                              textcoords="offset points", ha="center", fontsize=7)
    axis.axhline(0, color="#56616B", lw=.8)
    axis.set(title=f"Paired recoveries · ideal-only | {backend}-only",
             ylabel=f"({backend}-only − ideal-only) / trials", **intercept_axis)
    percent(axis, maximum=max(abs(pair.delta).max(), 1e-6))
    axis.legend(ncol=3, fontsize=7)


def main():
    args = parse_args()
    if (args.output_dir / FIGURE_NAME).resolve().is_relative_to(RESULTS.resolve()):
        raise SystemExit("--output-dir must be outside the published results directory")
    summary, paired, manifest = load_tables(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .3, "figure.facecolor": "white"})
    print(proposal_figure(summary, paired, args.output_dir, manifest, report_layout=args.report_layout))


if __name__ == "__main__":
    main()
