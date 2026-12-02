"""Plot the saved BB84 detector response to Eve's basis bias.

Run from the repository root with ``python validation/plot_bb84_bias.py``.
Use ``--variant report`` for the compact print figure or ``--output`` to
write either variant to a different path.
"""

import argparse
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
REPORT_OUTPUT = ROOT / "report" / "figures" / OUTPUT.name
DETECTORS = ("Pooled QBER", "Basis U2", "State U4")
COLORS = ("#176B87", "#BD501F", "#2F7556")
MARKERS = ("o", "s", "^")
LINESTYLES = ("-", "--", ":")
EVE_BIASES = (0.1, 0.5, 0.9)
SCENARIOS = ((False, 0.5), *((True, bias) for bias in EVE_BIASES))
POLICIES = (
    ("terminal", "Final decision at 100 checks", 5_000, ""),
    ("cumulative", "Scheduled decisions at 25, 50, and 100", 3_000, "(25, 50, 100)"),
)
REPORT_TITLES = ("(a) Final decision", "(b) Scheduled decisions")


def load_results():
    with ZipFile(BUNDLE) as archive, archive.open("bb84_settings.csv") as source:
        results = pd.read_csv(source)
    is_attack = results["is_attack"]
    selected = results[
        results["noise_profile"].eq("Erven reference")
        & results["retained_checks"].eq(100)
        & results["calibration_trials_per_state"].eq(10_000)
        & results["look_policy"].isin([policy[0] for policy in POLICIES])
        & (
            (~is_attack & results["intercept_fraction"].eq(0))
            | (
                is_attack & results["intercept_fraction"].eq(0.025)
                & results["eve_p_z"].isin(EVE_BIASES)
            )
        )
    ].copy()
    keys = ["look_policy", "detector", "baseline_fit", "is_attack", "eve_p_z"]
    expected = {
        (policy, detector, fit, attack, bias)
        for policy, _, _, _ in POLICIES
        for detector in DETECTORS
        for fit in range(1, 5)
        for attack, bias in SCENARIOS
    }
    actual = set(selected[keys].itertuples(index=False, name=None))
    if len(selected) != len(expected) or actual != expected:
        raise ValueError("Expected exactly one BB84 result per policy, detector, fit, and scenario")
    if not (selected["q_z"].eq(0.002) & selected["q_x"].eq(0.038)).all():
        raise ValueError("Unexpected noise rates for the Erven reference profile")
    for policy, _, trials, looks in POLICIES:
        rows = selected.loc[selected["look_policy"].eq(policy)]
        if not (rows["trials"].eq(trials) & rows["look_counts"].fillna("").eq(looks)).all():
            raise ValueError(f"Unexpected held-out trial count or check schedule for {policy}")
    expected_rates = selected["alarm_count"] / selected["trials"]
    saved_rates = selected["alarm_rate"]
    if not (saved_rates.between(0, 1) & (saved_rates - expected_rates).abs().le(1e-12)).all():
        raise ValueError("Invalid alarm rates in the saved sweep")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("readme", "report"), default="readme")
    parser.add_argument("--output", type=Path, help="Override the output image path")
    args = parser.parse_args(argv)
    report = args.variant == "report"
    output = args.output or (REPORT_OUTPUT if report else OUTPUT)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8 if report else 9.5})
    results = load_results()
    figsize = (6.6, 2.6) if report else (9.4, 4.9)
    figure, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for axis, (policy, title, trials, _), report_title in zip(axes, POLICIES, REPORT_TITLES):
        attack, noise = summarize(results, policy)
        for detector, color, marker, linestyle in zip(
            DETECTORS, COLORS, MARKERS, LINESTYLES,
        ):
            curve = attack.xs(detector, level="detector").sort_index()
            axis.errorbar(
                curve.index,
                curve["mean"],
                yerr=[curve["mean"] - curve["min"], curve["max"] - curve["mean"]],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.5 if report else 2,
                markersize=4.5 if report else 5,
                capsize=3,
                label=detector,
            )
        axis.axhline(0.05, color="0.35", linewidth=1, linestyle=(0, (2, 2)))
        axis.set(xlim=(0.04, 0.96), ylim=(0, 0.40))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=0.22)
        if report:
            axis.set_title(report_title, fontsize=8.5)
            axis.set_xlabel("Eve Z-basis probability, P(Z)")
            axis.set_xticks(EVE_BIASES)
            axis.set_yticks((0, 0.1, 0.2, 0.3, 0.4))
            for spine in ("top", "right"):
                axis.spines[spine].set_visible(False)
            continue

        axis.text(0.95, 0.053, "5% target", ha="right", va="bottom",
                  color="0.35", fontsize=7.8)
        axis.set_title(f"{title}\n{trials:,} held-out trials shared across fits", fontsize=10.5)
        axis.set_xlabel("Eve's Z-basis probability, P(Z)")
        axis.set_xticks(EVE_BIASES, ("10%", "50%", "90%"))
        rates = "  ·  ".join(
            f"{detector.replace('Basis ', '').replace('State ', '')} {noise.loc[detector]:.2%}"
            for detector in DETECTORS
        )
        axis.text(
            0.5, -0.27,
            "Held-out noise only, f=0 (mean across fits)\n" + rates,
            transform=axis.transAxes, ha="center", va="top", fontsize=8.2,
        )

    if report:
        axes[0].set_ylabel("Alarm rate")
        figure.subplots_adjust(left=0.09, right=0.985, top=0.765, bottom=0.177, wspace=0.10)
    else:
        axes[0].set_ylabel("Alarm probability at 2.5% interception")
        figure.suptitle("BB84 detector response depends on Eve's basis bias", fontsize=14, y=0.98)
        figure.text(
            0.5, 0.925,
            "Erven reference noise (Z 0.2%, X 3.8%) · 100 retained checks · "
            "four independently fitted 10,000-trial/state baselines",
            ha="center", fontsize=9.5,
        )
        figure.text(
            0.5, 0.015,
            "Points are means across four fits. Whiskers span the fit-to-fit range. "
            "Final and scheduled panels use separate seeded streams.",
            ha="center", fontsize=8, color="0.3",
        )
        figure.subplots_adjust(left=0.08, right=0.985, top=0.745, bottom=0.25, wspace=0.10)
    figure.legend(handles=axes[0].get_legend_handles_labels()[0], loc="upper center",
                  bbox_to_anchor=(0.5, 0.985 if report else 0.90), ncol=3, frameon=False)
    figure.savefig(output, dpi=300 if report else 180, facecolor="white",
                   bbox_inches=None if report else "tight")
    plt.close(figure)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
