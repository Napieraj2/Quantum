"""Plot the saved BB84 detector response to Eve's basis bias.

The figure uses the saved proposal sweep.
Run from the repository root with ``python validation/plot_bb84_bias.py``.
"""

from pathlib import Path
from zipfile import ZipFile

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "proposal_setting_results.zip"
OUTPUT = ROOT / "results" / "bb84_eve_basis.png"
DETECTORS = ("Pooled QBER", "Basis U2", "State U4")
COLORS = ("#176B87", "#BD501F", "#2F7556")
MARKERS = ("o", "s", "^")
LINESTYLES = ("-", "--", ":")
POLICIES = (
    ("terminal", "Final decision at 100 checks", 5_000),
    ("cumulative", "Scheduled decisions at 25, 50, and 100", 3_000),
)


def load_results():
    with ZipFile(BUNDLE) as archive, archive.open("bb84_settings.csv") as source:
        results = pd.read_csv(source)
    selected = results[
        results["noise_profile"].eq("Erven reference")
        & results["retained_checks"].eq(100)
        & results["calibration_trials_per_state"].eq(10_000)
        & results["look_policy"].isin([policy[0] for policy in POLICIES])
        & (
            (~results["is_attack"] & results["intercept_fraction"].eq(0))
            | (
                results["is_attack"]
                & results["intercept_fraction"].eq(0.025)
                & results["eve_p_z"].isin((0.1, 0.5, 0.9))
            )
        )
    ].copy()
    expected = {
        "look_policy": {"terminal", "cumulative"},
        "baseline_fit": {1, 2, 3, 4},
        "detector": set(DETECTORS),
    }
    for column, values in expected.items():
        if set(selected[column]) != values:
            raise ValueError(f"Unexpected {column} values in the saved sweep")
    attacked, noise = selected[selected["is_attack"]], selected[~selected["is_attack"]]
    if len(attacked) != 72 or len(noise) != 24:
        raise ValueError("The saved sweep does not contain the expected fitted-baseline rows")
    if set(attacked["eve_p_z"]) != {0.1, 0.5, 0.9}:
        raise ValueError("The saved sweep does not contain the expected Eve basis biases")
    for policy, _, trials in POLICIES:
        if set(selected.loc[selected["look_policy"].eq(policy), "trials"]) != {trials}:
            raise ValueError(f"Unexpected held-out trial count for {policy}")
    return selected


def summarize(results, policy):
    policy_rows = results[results["look_policy"].eq(policy)]
    attack = (
        policy_rows[policy_rows["is_attack"]]
        .groupby(["eve_p_z", "detector"])["alarm_rate"]
        .agg(["mean", "min", "max"])
    )
    noise = policy_rows[~policy_rows["is_attack"]].groupby("detector")["alarm_rate"].mean()
    return attack, noise


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    results = load_results()
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.9), sharey=True)
    handles = []
    for axis, (policy, title, trials) in zip(axes, POLICIES):
        attack, noise = summarize(results, policy)
        for detector, color, marker, linestyle in zip(
            DETECTORS, COLORS, MARKERS, LINESTYLES
        ):
            curve = attack.xs(detector, level="detector").sort_index()
            handle = axis.errorbar(
                curve.index,
                curve["mean"],
                yerr=[curve["mean"] - curve["min"], curve["max"] - curve["mean"]],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2,
                markersize=5,
                capsize=3,
                label=detector,
            )
            if axis is axes[0]:
                handles.append(handle)
        axis.axhline(0.05, color="0.35", linewidth=1, linestyle=(0, (2, 2)))
        axis.text(0.95, 0.053, "5% target", ha="right", va="bottom",
                  color="0.35", fontsize=7.8)
        axis.set_title(f"{title}\n{trials:,} held-out trials per fit", fontsize=10.5)
        axis.set_xlabel("Eve's Z-basis probability, P(Z)")
        axis.set_xticks((0.1, 0.5, 0.9), ("10%", "50%", "90%"))
        axis.set_xlim(0.04, 0.96)
        axis.set_ylim(0, 0.40)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=0.22)
        rates = "  ·  ".join(
            f"{detector.replace('Basis ', '').replace('State ', '')} {noise.loc[detector]:.2%}"
            for detector in DETECTORS
        )
        axis.text(
            0.5, -0.27,
            "Held-out noise only, f=0 (mean across fits)\n" + rates,
            transform=axis.transAxes, ha="center", va="top", fontsize=8.2,
        )

    axes[0].set_ylabel("Alarm probability at 2.5% interception")
    figure.suptitle("BB84 detector response depends on Eve's basis bias", fontsize=14, y=0.98)
    figure.text(
        0.5, 0.925,
        "Erven reference noise (Z 0.2%, X 3.8%) · 100 retained checks · "
        "four independently fitted 10,000-trial/state baselines",
        ha="center", fontsize=9.5,
    )
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.90),
                  ncol=3, frameon=False)
    figure.text(
        0.5, 0.015,
        "Points are means across four fits. Whiskers span the fit-to-fit range. "
        "Final and scheduled panels use separate seeded streams.",
        ha="center", fontsize=8, color="0.3",
    )
    figure.subplots_adjust(left=0.08, right=0.985, top=0.745, bottom=0.25, wspace=0.10)
    figure.savefig(OUTPUT, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
