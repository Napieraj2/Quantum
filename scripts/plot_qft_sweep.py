#!/usr/bin/env python3
"""Plot the saved QFT readout sweep without running the simulator or a QPU."""

from __future__ import annotations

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
from matplotlib.colors import Normalize  # noqa: E402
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
SCHEDULES = {
    "attempt_25_50_100": "25%, 50%, 100%",
    "attempt_10_50_90_100": "10%, 50%, 90%, 100%",
    "attempt_last_two": "Last two attempts",
    "attempt_random": "Random 2–4 decisions",
}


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
              for name in ("summary", "paired", "by_secret")}
    filters = {"setting_id", "block_qubits", "q_z", "q_x", "noise_name", "eve_count",
               "intercept_probability", "eve_z_probabilities", "redraw_probability",
               "confirmation"}
    required = {
        "summary": {"study", "attempts", "fit_trials", "cohort", "mode", "detector",
                    "schedule", "policy", "trials", "noise_trials", "noise_alarm_count",
                    "correct_recovery", "accepted", "exposed"} | filters,
        "paired": {"study", "attempts", "fit_trials", "cohort", "detector", "schedule",
                   "policy", "trials", "correct_recovery_ideal_only",
                   "correct_recovery_hardware_only", "accepted_ideal_only",
                   "accepted_hardware_only", "exposed_ideal_only", "exposed_hardware_only"} | filters,
        "by_secret": {"study", "attempts", "fit_trials", "cohort", "mode", "detector",
                      "schedule", "policy", "secret", "trials", "correct_recovery",
                      "accepted", "exposed"} | filters,
    }
    for name, frame in tables.items():
        missing = required[name] - set(frame)
        if missing:
            raise ValueError(f"{name}.csv.gz missing columns: {sorted(missing)}")
    if "any_alarm_target" not in manifest or "backend" not in manifest.get("baseline", {}):
        raise ValueError("manifest must record any_alarm_target and baseline.backend")
    return tables["summary"], tables["paired"], tables["by_secret"], manifest


def pick(frame, studies, attempts=None, fit=None, cohort=None, schedule=MAIN, policy="reject"):
    studies = (studies,) if isinstance(studies, str) else studies
    keep = frame.study.isin(studies)
    if attempts is not None:
        keep &= frame.attempts == attempts
    if fit is not None:
        keep &= frame.fit_trials == fit
    if cohort is not None:
        keep &= frame.cohort == cohort
    if schedule is not None:
        keep &= frame.schedule == schedule
    if policy is not None:
        keep &= frame.policy == policy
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


def noise_label(frame, *, link=False):
    name = str(one_value(frame, "noise_name"))
    return "Erven link noise" if link and name == "Erven reference" else name


def count_word(value):
    return {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}.get(
                int(value), f"{int(value)}")


def x_only(series):
    return series.map(lambda value: all(probability == 0 for probability in json.loads(value)))


def wilson(events, trials):
    events, trials = np.asarray(events, float), np.asarray(trials, float)
    p, z = events / trials, 1.959963984540054
    center = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    radius = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / (1 + z*z/trials)
    return (np.minimum(np.clip(center - radius, 0, 1), p),
            np.maximum(np.clip(center + radius, 0, 1), p))


def rates(frame, groups, event, denominator="trials"):
    result = frame.groupby(groups, as_index=False).agg(
        events=(event, "sum"), total=(denominator, "sum"), cells=(event, "size"),
        nonzero=(event, lambda values: int((values > 0).sum())))
    result["rate"] = result.events / result.total
    result["lo"], result["hi"] = wilson(result.events, result.total)
    return result


def percent(axis, maximum):
    decimals = 3 if maximum < .001 else 2 if maximum < .01 else 1 if maximum < .1 else 0
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=decimals))


def heatmap(axis, table, rows, columns, title, cmap, vmax):
    indexed = table.set_index(["eve_count", "intercept_probability"])
    data = np.full((len(rows), len(columns)), np.nan)
    labels = np.empty(data.shape, object)
    for i, k in enumerate(rows):
        for j, f in enumerate(columns):
            if (k, f) in indexed.index:
                row = indexed.loc[(k, f)]
                data[i, j] = row.rate
                labels[i, j] = f"{row.rate:.2%}\n{int(row.events)}/{int(row.total)}"
    image = axis.imshow(data, cmap=cmap, norm=Normalize(0, max(vmax, 1e-6)), aspect="auto")
    midpoint = max(vmax, 1e-6) * .52
    for (i, j), label in np.ndenumerate(labels):
        if label:
            axis.text(j, i, label, ha="center", va="center", fontsize=7,
                      color="white" if data[i, j] < midpoint else "#17202A")
    axis.set(xticks=range(len(columns)), yticks=range(len(rows)),
             xticklabels=[f"{100*f:g}%" for f in columns], yticklabels=rows,
             xlabel="Per-Eve interception probability", ylabel="Coalition size, K", title=title)
    axis.grid(False)
    return image


def save(fig, folder, name):
    fig.savefig(folder / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def proposal_figure(summary, paired, out, manifest):
    projection = pick(summary, "proposal", cohort="screen")
    if projection.empty:
        raise ValueError("proposal endpoint rows are missing")
    attempts = projection.attempts.max()
    fit = max(projection.loc[projection.attempts == attempts, "fit_trials"])
    data = pick(summary, "proposal", attempts, fit, "screen")
    paired = matched_paired(data, pick(paired, "proposal", attempts, fit, "screen"))
    if data.empty or paired.empty:
        raise ValueError("proposal endpoint rows are missing")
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
        for mode, offset, color in (("ideal", -.06, "#56616B"), ("hardware_informed", .06, "#176B87")):
            rows = block[block["mode"] == mode].set_index("intercept_probability").reindex(fs)
            y = rows.rate.to_numpy()
            axis.errorbar(x + offset, y, yerr=[y-rows.lo, rows.hi-y], fmt=MODE_MARKER[mode],
                          color=color, capsize=2, label=mode_label[mode])
            for xx, yy, count in zip(x+offset, y, rows.events):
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
        for mode, offset, color in (("ideal", -.10, "#56616B"), ("hardware_informed", .10, "#176B87")):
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
    fig.suptitle("Recovery and false alarms across the proposal grid", fontsize=14, weight="bold", y=1.02)
    profile_count = len(data[["noise_name", "q_z", "q_x"]].drop_duplicates())
    redraws = ", ".join(f"{value:g}" for value in sorted(data.redraw_probability.unique()))
    fig.text(.5, -.02, f"Screening cohort only · full {attempts:g}-attempt schedule · "
             f"{fit:,.0f}-path fit · reject on alarm · all {count_word(profile_count)} noise profiles "
             f"and λ = {redraws}.\nTop bars show 95% Wilson intervals for the grid's pooled shares. "
             f"{backend}-informed uses the saved readout errors in simulation.",
             ha="center", fontsize=8)
    save(fig, out, "proposal_recovery_readout.png")


def stress_figure(summary, out, manifest):
    data = pick(summary, "stress", cohort="screen", schedule=None)
    data = data[x_only(data.eve_z_probabilities) & (data.detector == DETECTORS[0])]
    if data.empty:
        raise ValueError("X-only stress rows are missing")
    fit = max(data.fit_trials)
    data = data[data.fit_trials == fit]
    confirmed = data[data.confirmation]
    reference_fields = ["block_qubits", "q_z", "q_x"]
    reference = confirmed[reference_fields].drop_duplicates()
    if len(reference) != 1:
        raise ValueError("stress plots require a confirmed block width and link-noise pair")
    data = data.merge(reference, on=reference_fields)
    _, mode_label = backend_labels(manifest)
    main = data[data.schedule == MAIN]
    caps = sorted(main.attempts.unique())
    if not caps:
        raise ValueError("stress heatmaps require the main schedule")
    # Use the block-width comparison's cap when the stress rows include it.
    width_caps = pick(summary, "width", cohort="screen").attempts
    heat_cap = max(set(caps).intersection(width_caps), default=caps[-1])
    main = main[main.attempts == heat_cap]
    examples = data.loc[data.confirmation, ["eve_count", "intercept_probability"]].drop_duplicates()
    if examples.empty:
        raise ValueError("stress line projection requires a confirmed X-only setting")
    example = examples.sort_values(["eve_count", "intercept_probability"]).iloc[-1]
    example_k, example_f = int(example.eve_count), float(example.intercept_probability)
    ks, fs = sorted(main.eve_count.unique()), sorted(main.intercept_probability.unique())
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), constrained_layout=True)
    maxima = {event: rates(main, ["mode", "eve_count", "intercept_probability"], event).rate.max()
              for event in ("correct_recovery", "exposed")}
    for i, mode in enumerate(MODES):
        rows = main[main["mode"] == mode]
        for j, (event, title, cmap) in enumerate((
                ("correct_recovery", "Correct recovery", "cividis"),
                ("exposed", "Exposed and accepted", "magma"))):
            heatmap(axes[i, j], rates(rows, ["eve_count", "intercept_probability"], event),
                    ks, fs, f"{mode_label[mode]}\n{title}", cmap, maxima[event])
        axis = axes[i, 2]
        schedule_rows = data[(data["mode"] == mode) & (data.eve_count == example_k)
                             & data.intercept_probability.eq(example_f)]
        for n, schedule in enumerate(SCHEDULES):
            if schedule not in set(schedule_rows.schedule):
                continue
            row = rates(schedule_rows[schedule_rows.schedule == schedule], ["attempts"],
                        "correct_recovery").set_index("attempts").reindex(caps)
            axis.errorbar(caps, row.rate, yerr=[row.rate-row.lo, row.hi-row.rate], marker=("o","s","^","D")[n],
                          color=("#176B87","#BD501F","#2F7556","#6A51A3")[n], capsize=2,
                          label=SCHEDULES[schedule])
        axis.set(title=f"Extra retransmissions · K={example_k}, f={100*example_f:g}%\n{mode_label[mode]}",
                 xlabel="Attempt cap", ylabel="Correct recovery / attacked trials",
                 xticks=caps, ylim=(0, None))
        percent(axis, maximum=max(schedule_rows.correct_recovery.sum()/schedule_rows.trials.sum(), .001))
        if i == 0:
            axis.legend(fontsize=7)
    fig.suptitle("Recovery and key exposure with X-only Eves", fontsize=14, weight="bold")
    width = int(one_value(data, "block_qubits"))
    fig.text(.5, -.02, f"Screening cohort · {count_word(width)}-qubit blocks · "
             f"{noise_label(data, link=True)} · pooled-error detector · reject on alarm.\n"
             f"Heatmaps share a scale at {heat_cap:g} attempts. Lines compare {count_word(len(caps))} attempt caps. "
             "Counts show events/trials. Bars are 95% Wilson intervals.",
             ha="center", fontsize=8)
    save(fig, out, "x_only_stress_windows.png")


def tradeoff_figure(summary, paired, out, manifest):
    data = pick(summary, "stress", cohort="combined", policy=None)
    data = data[data.confirmation & x_only(data.eve_z_probabilities) & (data.detector == DETECTORS[0])]
    if data.empty:
        raise ValueError("combined X-only stress confirmation rows are missing")
    fit = max(data.fit_trials)
    data = data[data.fit_trials == fit]
    for column in ("attempts", "block_qubits", "intercept_probability", "q_z", "q_x"):
        one_value(data, column)
    paired = pick(paired, "stress", fit=fit, cohort="combined", policy=None)
    paired = paired[paired.detector == DETECTORS[0]]
    paired = matched_paired(data, paired)
    backend, mode_label = backend_labels(manifest)
    policies = [p for p in ("reject", "reset") if p in set(data.policy)]
    eve_counts = sorted(data.eve_count.unique())
    categories = [(p, k) for p in policies for k in eve_counts]
    labels = [f"{p.title()}\nK={k}" for p, k in categories]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), constrained_layout=True)
    for axis, (event, denominator, title) in zip(axes.flat[:3], (
            ("exposed", "trials", "Exposed keys per attacked session"),
            ("exposed", "accepted", "Exposure among accepted keys"),
            ("accepted", "trials", "Bob's key acceptance"))):
        table = rates(data, ["policy", "eve_count", "mode"], event, denominator)
        for mode, offset, color in (("ideal", -.08, "#56616B"), ("hardware_informed", .08, "#176B87")):
            rows = table[table["mode"] == mode].set_index(["policy", "eve_count"]).reindex(categories)
            x, y = np.arange(len(categories))+offset, rows.rate.to_numpy()
            axis.errorbar(x, y, yerr=[y-rows.lo, rows.hi-y], fmt=MODE_MARKER[mode], color=color,
                          capsize=2, label=mode_label[mode])
            for xx, yy, n, total in zip(x, y, rows.events, rows.total):
                axis.annotate(f"{int(n)}/{int(total)}", (xx, yy), xytext=(0, 7),
                              textcoords="offset points", ha="right" if offset < 0 else "left",
                              va="bottom", fontsize=7, color=color)
        axis.set(title=title, xticks=range(len(categories)), xticklabels=labels,
                 xlim=(-.58, len(categories)-.42),
                 ylim=(0, min(1.12, max(.05, table.hi.max()*1.12))))
        percent(axis, maximum=table.hi.max())
    axes[0, 0].set_ylabel("Share")
    switch = []
    for policy, k in categories:
        row = paired[(paired.policy == policy) & (paired.eve_count == k)]
        for event in ("accepted", "exposed"):
            a, b, n = row[f"{event}_ideal_only"].sum(), row[f"{event}_hardware_only"].sum(), row.trials.sum()
            switch.append((event, (b-a)/n, a, b))
    axis = axes[1, 1]
    for event, marker, offset in (("accepted", "o", -.08), ("exposed", "s", .08)):
        rows = [item for item in switch if item[0] == event]
        y = [item[1] for item in rows]
        axis.plot(np.arange(len(categories))+offset, y, marker, label=event.title())
        for xx, yy, item in zip(np.arange(len(categories))+offset, y, rows):
            above = event == "accepted"
            axis.annotate(f"{int(item[2])} | {int(item[3])}", (xx, yy),
                          xytext=(0, 8 if above else -12), textcoords="offset points",
                          ha="center", va="bottom" if above else "top", fontsize=7)
    axis.axhline(0, color="#56616B", lw=.8)
    axis.set(title=f"Paired outcomes · ideal-only | {backend}-only",
             ylabel=f"({backend}-only − ideal-only) / trials",
             xticks=range(len(categories)), xticklabels=labels)
    percent(axis, maximum=max(abs(np.array([item[1] for item in switch])).max(), .001))
    axis.margins(y=.15)
    axis.legend()
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("How rejecting or clearing alarms changes key exposure", fontsize=14, weight="bold", y=1.02)
    fewest, most = int(data.trials.min()), int(data.trials.max())
    trials = f"{fewest:,}" if fewest == most else f"{fewest:,}–{most:,}"
    width = int(one_value(data, "block_qubits"))
    f = float(one_value(data, "intercept_probability"))
    attempts = int(one_value(data, "attempts"))
    fig.text(.5, -.02, f"Combined {trials}-trial cohorts · X-only · {count_word(width)}-qubit blocks · "
             f"f={100*f:g}% per Eve · {attempts:,} attempts · {noise_label(data, link=True)} · pooled-error detector.\n"
             "Counts show both exposure denominators. Bars are 95% Wilson intervals.",
             ha="center", fontsize=8)
    save(fig, out, "assignment_policy_tradeoff.png")


def secret_heat(axis, frame, event, title, cmap):
    table = frame.groupby(["detector", "secret"], as_index=False).agg(events=(event, "sum"), total=("trials", "sum"))
    table["rate"] = table.events/table.total
    indexed, secrets = table.set_index(["detector", "secret"]), range(16)
    data = np.full((len(DETECTORS), 16), np.nan)
    cell_labels = []
    for i, detector in enumerate(DETECTORS):
        for secret in secrets:
            if (detector, secret) in indexed.index:
                row = indexed.loc[(detector, secret)]
                data[i, secret] = row.rate
                cell_labels.append((i, secret, int(row.events), row.rate))
    image = axis.imshow(data, cmap=cmap, norm=Normalize(0, max(np.nanmax(data), 1e-6)), aspect="auto")
    midpoint = max(np.nanmax(data), 1e-6) * .52
    for i, secret, events, rate in cell_labels:
        axis.text(secret, i, f"{events}\n{rate:.1%}", ha="center", va="center", fontsize=6,
                  color="white" if rate < midpoint else "#17202A")
    axis.set(title=title, xticks=range(16), xticklabels=[f"{v:04b}" for v in secrets],
             yticks=range(3), yticklabels=[SHORT[d] for d in DETECTORS], xlabel="Repeated secret")
    axis.tick_params(axis="x", rotation=90, labelsize=6)
    axis.grid(False)
    return image


def block_secret_figure(summary, by_secret, out, manifest):
    reference_fields = ["attempts", "q_z", "q_x", "eve_count", "intercept_probability",
                        "eve_z_probabilities", "redraw_probability"]
    widths = pick(summary, "width", cohort="screen")
    reference = widths[reference_fields].drop_duplicates()
    if len(reference) != 1:
        raise ValueError("block-width comparison requires one shared benchmark setting")
    projection = pick(summary, ("stress", "width"), cohort="screen").merge(
        reference, on=reference_fields,
    )
    data = projection[projection.fit_trials == projection.fit_trials.max()]
    attempts = one_value(data, "attempts")

    secrets = pick(by_secret, "proposal", cohort="combined")
    secrets = secrets[secrets.confirmation & (secrets["mode"] == "hardware_informed")]
    if secrets.empty:
        raise ValueError("combined proposal confirmation rows are missing from by_secret")
    secret_fit = max(secrets.fit_trials)
    secrets = secrets[secrets.fit_trials == secret_fit]
    backend, mode_label = backend_labels(manifest)
    blocks = sorted(data.block_qubits.unique())
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), constrained_layout=True)
    for axis, event, title in ((axes[0,0], "correct_recovery", "Recovery before alarm"),
                               (axes[0,1], "accepted", "Bob's key acceptance")):
        table = rates(data, ["block_qubits", "detector", "mode"], event)
        for detector in DETECTORS:
            for mode in MODES:
                rows = table[(table.detector==detector)&(table["mode"]==mode)].set_index("block_qubits").reindex(blocks)
                axis.errorbar(blocks, rows.rate, yerr=[rows.rate-rows.lo, rows.hi-rows.rate],
                              marker=MODE_MARKER[mode], linestyle="-" if mode=="ideal" else "--",
                              color=COLORS[detector], alpha=.72 if mode=="ideal" else 1, capsize=2,
                              label=f"{SHORT[detector]} · {mode_label[mode]}")
        axis.set(title=title, xlabel="QFT block size", ylabel="Share of attacked trials", xticks=blocks, ylim=(0,None))
        percent(axis, maximum=table.hi.max())
    for axis, event, title, cmap in ((axes[1,0], "correct_recovery", "Secret-specific recovery", "cividis"),
                                     (axes[1,1], "accepted", "Secret-specific acceptance", "magma")):
        image = secret_heat(axis, secrets, event,
                            f"{title} · proposal confirmation\n{backend}-informed counts and rates", cmap)
        bar = fig.colorbar(image, ax=axis, fraction=.03, pad=.015)
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(.5, 1.035), fontsize=6.5)
    fig.suptitle("Block width and repeated-secret structure", fontsize=14, weight="bold", y=1.075)
    top_k = int(one_value(data, "eve_count"))
    top_f = float(one_value(data, "intercept_probability"))
    top_biases = json.loads(one_value(data, "eve_z_probabilities"))
    top_basis = "X-only" if all(p == 0 for p in top_biases) else f"P(Z)={top_biases}"
    lower_trials = int(one_value(
        secrets.groupby(["setting_id", "detector", "mode", "schedule", "policy"],
                        as_index=False).trials.sum(), "trials"))
    lower_width = int(one_value(secrets, "block_qubits"))
    lower_k = int(one_value(secrets, "eve_count"))
    lower_f = float(one_value(secrets, "intercept_probability"))
    lower_redraw = float(one_value(secrets, "redraw_probability"))
    biases = json.loads(one_value(secrets, "eve_z_probabilities"))
    if not np.allclose(biases, biases[0]):
        raise ValueError("proposal confirmation requires a common Eve basis bias")
    lower_noise = noise_label(secrets).replace(",", "")
    if lower_noise == "2% mean higher Z":
        lower_noise = "2% mean higher-Z noise"
    fig.text(.5, -.02, f"Top: screening cohort, {top_basis} K={top_k}, f={100*top_f:g}%, "
             f"{noise_label(data, link=True)}, {attempts:g} attempts.\n"
             f"Bottom: prespecified {lower_trials:,}-trial proposal confirmation ({lower_width}-qubit, "
             f"{lower_noise}, K={lower_k}, P(Z)={biases[0]:g}, f={100*lower_f:g}%, λ={lower_redraw:g}). "
             "All use the main schedule and reject on alarm. Top bars are 95% Wilson intervals.",
             ha="center", fontsize=8)
    save(fig, out, "block_secret_structure.png")


def main():
    args = parse_args()
    summary, paired, by_secret, manifest = load_tables(args.input_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .3, "figure.facecolor": "white"})
    proposal_figure(summary, paired, args.output_dir, manifest)
    stress_figure(summary, args.output_dir, manifest)
    tradeoff_figure(summary, paired, args.output_dir, manifest)
    block_secret_figure(summary, by_secret, args.output_dir, manifest)
    for name in ("proposal_recovery_readout.png", "x_only_stress_windows.png",
                 "assignment_policy_tradeoff.png", "block_secret_structure.png"):
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
