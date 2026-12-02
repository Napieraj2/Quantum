"""Regenerate the independent BB84 validation controls.

State preparation and sifting follow Bennett and Brassard, pp. 175–177.
https://arxiv.org/abs/2003.06557
The uniform intercept-resend control follows Scarani et al., §I.B.5.
https://arxiv.org/abs/0802.4155

Ian Chuang contributed the fixed-count, known-rate exact power calculation.
Its attack and score definitions follow project proposal §2, and its reference
basis-error rates follow Erven et al., §4 (https://arxiv.org/abs/0901.0960v2).
It deliberately remains independent of the active BB84 simulator.

Run from the repo root:
    python validation/independent_bb84_validation.py
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import binom, norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEED = 20261026
ROUNDS_PER_TEST = 400_000
INTERCEPT_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
STATES = ("Z0", "Z1", "X+", "X-")
BASELINE = np.array([0.002, 0.002, 0.038, 0.038], dtype=float)
COUNTS = np.array([25, 25, 25, 25], dtype=int)
F_VALUES = (0.0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20)
R_VALUES = (0.5, 0.9)
ALPHA = 0.05
POWER_TRIALS = 50_000
POWER_SEED = 20261114
# Some editors run the code without a file path. Use the repo folder in that case.
if "__file__" in globals():
    OUTPUT_DIR = Path(__file__).resolve().parent / "results"
else:
    current = Path.cwd()
    folder = current / "validation" if (current / "validation").is_dir() else current
    OUTPUT_DIR = folder / "results"


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def measurement_probabilities():
    """Probabilities for the four BB84 states measured in Z or X."""
    zero = np.array([1.0, 0.0], dtype=complex)
    one = np.array([0.0, 1.0], dtype=complex)
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2)
    prepared = (zero, one, h @ zero, h @ one)

    # Each row is one prepared state; the two columns are Z and X measurements.
    return np.array([
        [np.abs(state) ** 2, np.abs(h @ state) ** 2]
        for state in prepared
    ])


def xor_error_probabilities(baseline, attack):
    """Combine independent attack and background bit flips."""
    baseline = np.asarray(baseline, dtype=float)
    return baseline + (1 - 2 * baseline) * np.asarray(attack, dtype=float)


def simulate_rounds(n, f, baseline_errors, seed):
    """Send n BB84 states through a partial intercept-resend attack."""
    q0 = np.asarray(baseline_errors, dtype=float)
    if n <= 0 or not 0 <= f <= 1:
        raise ValueError("n must be positive and f must be between 0 and 1")
    if (
        q0.shape != (4,)
        or not np.all(np.isfinite(q0))
        or np.any((q0 < 0) | (q0 >= 0.5))
    ):
        raise ValueError("Provide four baseline error rates between 0 and 0.5")

    rng = np.random.default_rng(seed)

    # Alice chooses a bit and basis. Bob independently chooses his basis.
    alice_basis = rng.integers(0, 2, n, dtype=np.int8)  # 0: Z, 1: X
    alice_bit = rng.integers(0, 2, n, dtype=np.int8)
    bob_basis = rng.integers(0, 2, n, dtype=np.int8)

    # Eve measures in a random basis on the rounds she intercepts.
    intercepted = rng.random(n) < f
    eve_basis = rng.integers(0, 2, n, dtype=np.int8)
    eve_random_bit = rng.integers(0, 2, n, dtype=np.int8)
    eve_bit = np.where(eve_basis == alice_basis, alice_bit, eve_random_bit)

    # Without Eve, Bob gets Alice's state. With Eve, he gets her resent state.
    received_basis = np.where(intercepted, eve_basis, alice_basis)
    received_bit = np.where(intercepted, eve_bit, alice_bit)
    bob_random_bit = rng.integers(0, 2, n, dtype=np.int8)
    bob_bit = np.where(bob_basis == received_basis, received_bit, bob_random_bit)

    # This extra error is a flip of Bob's measured bit, not a hardware noise model.
    state_id = 2 * alice_basis + alice_bit  # Z0, Z1, X+, X-
    baseline_flip = (rng.random(n) < q0[state_id]).astype(np.int8)
    bob_bit = np.bitwise_xor(bob_bit, baseline_flip)

    # Sifting: only compare rounds where Alice and Bob used the same basis.
    keep = alice_basis == bob_basis
    wrong_bit = bob_bit[keep] != alice_bit[keep]
    kept_states = state_id[keep]
    counts = np.bincount(kept_states, minlength=4)
    errors = np.bincount(kept_states[wrong_bit], minlength=4)

    total = int(counts.sum())
    error_total = int(errors.sum())
    if total == 0:
        raise ValueError("No rounds left after basis sifting")
    return {
        "transmitted": n,
        "intercept_fraction": f,
        "sifted": total,
        "errors": error_total,
        "qber": error_total / total,
        "state_counts": counts,
        "state_errors": errors,
    }


def save_measurement_cases(folder):
    actual = measurement_probabilities()
    expected = np.array([
        [[1.0, 0.0], [0.5, 0.5]],  # Z0
        [[0.0, 1.0], [0.5, 0.5]],  # Z1
        [[0.5, 0.5], [1.0, 0.0]],  # X+
        [[0.5, 0.5], [0.0, 1.0]],  # X-
    ])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    rows = (
        [state, basis, f"{actual[i, j, 0]:.6f}", f"{actual[i, j, 1]:.6f}"]
        for i, state in enumerate(STATES)
        for j, basis in enumerate(("Z", "X"))
    )
    _write_csv(
        folder / "eight_case_probabilities.csv",
        ["prepared", "measured_basis", "P(outcome0)", "P(outcome1)"], rows,
    )
    print("PASS: all eight state/basis measurement probabilities")


def save_ideal_qber(folder):
    rows = []
    for i, f in enumerate(INTERCEPT_FRACTIONS):
        result = simulate_rounds(ROUNDS_PER_TEST, f, (0, 0, 0, 0), SEED + i)
        predicted = f / 4
        # Standard error for the observed QBER over the sifted sample.
        se = np.sqrt(predicted * (1 - predicted) / result["sifted"])
        tolerance = 6 * se + 2 / result["sifted"]
        if abs(result["qber"] - predicted) > tolerance:
            raise AssertionError(f"f={f}: measured QBER is too far from f/4")

        rows.append((f, result["transmitted"], result["sifted"],
                     result["errors"], predicted, result["qber"], se))

    _write_csv(
        folder / "intercept_resend_ideal.csv",
        ["intercept_fraction_f", "transmitted_rounds_N", "sifted_rounds_M",
         "errors_E", "analytic_f_over_4", "empirical_QBER", "binomial_SE"],
        rows,
    )

    print("PASS: simulated QBER agrees with f/4")
    print("f      sifted bits   errors   simulated QBER   expected QBER")
    for f, _, m, e, predicted, measured, _ in rows:
        print(f"{f:0.1f}    {m:>8}       {e:>5}        {measured:.5f}          {predicted:.5f}")
    return rows


def save_state_errors(folder):
    f = 0.2
    q0 = np.array((0.01, 0.03, 0.05, 0.11))
    data = simulate_rounds(ROUNDS_PER_TEST, f, q0, SEED + 100)

    # A baseline flip and an attack error cancel if they both happen.
    predicted = xor_error_probabilities(q0, f / 4)
    rows = []
    for i, state in enumerate(STATES):
        measured = data["state_errors"][i] / data["state_counts"][i]
        se = np.sqrt(predicted[i] * (1 - predicted[i]) / data["state_counts"][i])
        if abs(measured - predicted[i]) > 6 * se + 2 / data["state_counts"][i]:
            raise AssertionError(f"{state}: error rate is outside the expected range")
        rows.append([state, data["state_counts"][i], data["state_errors"][i],
                     q0[i], predicted[i], measured, se])
    _write_csv(
        folder / "state_conditioned_xor_model.csv",
        ["state", "m_s", "E_s", "q0_s", "analytic_q_s(f)",
         "empirical_error_rate", "SE"], rows,
    )
    print("PASS: four-state baseline error check")


def save_plot(rows, folder):
    fractions = np.array([row[0] for row in rows])
    measured = np.array([row[5] for row in rows])
    errors = np.array([1.96 * row[6] for row in rows])
    x_line = np.linspace(0, 1, 101)

    fig, ax = plt.subplots(figsize=(7.6, 4.15), dpi=170)
    ax.plot(100 * x_line, 25 * x_line, label="Expected QBER = f/4", lw=1.8)
    ax.errorbar(100 * fractions, 100 * measured, yerr=100 * errors,
                fmt="o", capsize=3, label="Simulated QBER (approx. 95% error bars)")
    ax.set(title="BB84 intercept-resend: theory vs simulation",
           xlabel="Intercepted signals (%)", ylabel="Sifted-bit error rate (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(folder / "bb84_ideal_validation.png", bbox_inches="tight")
    plt.close(fig)


def bit_error_probs(f, r, q=BASELINE):
    """Expected state-error probabilities under partial intercept-resend."""
    if not 0 <= f <= 1 or not 0 <= r <= 1:
        raise ValueError("f and r must both be between 0 and 1")
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Expected four baseline probabilities between 0 and 1")
    attack = np.array([f * (1 - r) / 2] * 2 + [f * r / 2] * 2)
    return xor_error_probabilities(q, attack)


def count_grid(n):
    n = np.asarray(n)
    if n.shape != (4,) or not np.issubdtype(n.dtype, np.integer) or np.any(n < 0):
        raise ValueError("Expected four nonnegative integer state counts")
    shape = tuple(int(k) + 1 for k in n)
    return np.indices(shape, dtype=np.int16).reshape(4, -1).T


def joint_probability(grid, n, p):
    grid, n, p = np.asarray(grid), np.asarray(n), np.asarray(p, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != 4:
        raise ValueError("Expected one four-state error count per row")
    if n.shape != (4,) or p.shape != (4,):
        raise ValueError("Expected four state counts and four probabilities")
    if (not np.isfinite(p).all() or np.any((grid < 0) | (grid > n))
            or np.any((p < 0) | (p > 1))):
        raise ValueError("Counts or probabilities are outside their support")
    pmf = np.ones(len(grid), dtype=float)
    for state in range(4):
        pmf *= binom.pmf(grid[:, state], int(n[state]), float(p[state]))
    return pmf


def statistics_from_counts(grid, n, q):
    grid, n, q = np.asarray(grid), np.asarray(n), np.asarray(q, dtype=float)
    if grid.ndim != 2 or grid.shape[1] != 4 or n.shape != (4,) or q.shape != (4,):
        raise ValueError("Expected four state counts and four baseline rates")
    if np.any((q <= 0) | (q >= 1)):
        raise ValueError("Score control requires baselines strictly between 0 and 1")
    if not (q[0] == q[1] and q[2] == q[3]):
        raise ValueError("This U2/U4 comparison assumes equal rates within each basis")
    conditioned = np.zeros(len(grid), dtype=float)
    for indices in ((0, 1), (2, 3)):
        q_basis = np.mean(q[list(indices)])
        weight = (1 - 2 * q_basis) / (q_basis * (1 - q_basis))
        conditioned += weight * (
            grid[:, list(indices)].sum(axis=1) - n[list(indices)].sum() * q_basis
        )
    # Equal within-basis rates make the proposal's U2 and U4 scores identical.
    conditioned = np.round(conditioned, 9)
    return {"pooled": grid.sum(axis=1).astype(float),
            "U2": conditioned, "U4": conditioned}


def cutoff_exact(statistic, probability, alpha=ALPHA):
    """Cutoff for the strict rule statistic > cutoff (no random ties)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    statistic = np.asarray(statistic, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if statistic.ndim != 1 or probability.shape != statistic.shape:
        raise ValueError("Statistic and probability must be equal-length vectors")
    if not np.isfinite(statistic).all() or np.any(probability < 0):
        raise ValueError("Statistics must be finite and probabilities nonnegative")
    if not np.isclose(probability.sum(), 1.0, atol=1e-11, rtol=0):
        raise ValueError("Probabilities must sum to one")
    order = np.argsort(statistic, kind="stable")
    cdf = np.cumsum(probability[order])
    index = min(int(np.searchsorted(cdf, 1 - alpha, side="left")), len(order) - 1)
    return float(statistic[order[index]])


def normal_power(name, cutoff, n, q, p):
    if name == "pooled":
        mean = float(np.dot(n, p))
        variance = float(np.dot(n, p * (1 - p)))
        boundary = cutoff + 0.5  # Continuity correction for the integer count.
    elif name in ("U2", "U4"):
        basis = np.repeat([np.mean(q[:2]), np.mean(q[2:])], 2)
        detector_baseline = basis if name == "U2" else q
        weights = (1 - 2 * detector_baseline) / (
            detector_baseline * (1 - detector_baseline)
        )
        mean = float(np.dot(weights * n, p - detector_baseline))
        variance = float(np.dot(weights * weights * n, p * (1 - p)))
        boundary = cutoff
    else:
        raise ValueError("name must be 'pooled', 'U2', or 'U4'")
    if variance == 0:
        return float(mean > boundary)
    return float(norm.sf((boundary - mean) / np.sqrt(variance)))


def calculate(trials=POWER_TRIALS, seed=POWER_SEED, *, match_false_alarm=False):
    """Enumerate exact power with strict cutoffs or matched false-alarm rates."""
    grid = count_grid(COUNTS)
    null_mass = joint_probability(grid, COUNTS, BASELINE)
    statistics = statistics_from_counts(grid, COUNTS, BASELINE)
    names = ("pooled", "U2")
    cutoffs = {name: cutoff_exact(statistics[name], null_mass) for name in names}
    above = {name: statistics[name] > cutoffs[name] for name in names}
    tied = {name: statistics[name] == cutoffs[name] for name in names}
    strict_sizes = {name: float(null_mass[above[name]].sum()) for name in names}
    null_sizes = strict_sizes.copy()
    tie_probabilities = dict.fromkeys(names, 0.0)
    tie_rng = None
    if match_false_alarm:
        tie_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        for name in names:
            tie_mass = float(null_mass[tied[name]].sum())
            # Choose the rejection fraction at the cutoff that fills the size gap.
            tie_probabilities[name] = float(np.clip((ALPHA - strict_sizes[name]) / tie_mass, 0, 1))
            null_sizes[name] += tie_probabilities[name] * tie_mass
        if any(abs(size - ALPHA) > 1e-10 for size in null_sizes.values()):
            raise AssertionError("The exact single-look false-alarm target was not matched")
    elif any(size > ALPHA + 1e-10 for size in null_sizes.values()):
        raise AssertionError("The exact single-look false-alarm target was exceeded")

    rng, rows = np.random.default_rng(seed), []
    for r in R_VALUES:
        for f in F_VALUES:
            p = bit_error_probs(f, r)
            attacked_mass = joint_probability(grid, COUNTS, p)
            observed = statistics_from_counts(
                rng.binomial(COUNTS, p, size=(trials, 4)), COUNTS, BASELINE,
            )
            tie_draws = tie_rng.random(trials) if tie_rng is not None else None
            for name in names:
                exact = float(attacked_mass[above[name]].sum())
                rejected = observed[name] > cutoffs[name]
                if match_false_alarm:
                    gamma = tie_probabilities[name]
                    exact += gamma * float(attacked_mass[tied[name]].sum())
                    rejected |= (observed[name] == cutoffs[name]) & (tie_draws < gamma)
                    comparison = {"cutoff_tie_probability": gamma}
                else:
                    comparison = {
                        "power_normal_approx": normal_power(name, cutoffs[name], COUNTS, BASELINE, p),
                    }
                empirical = float(rejected.mean())
                rows.append({
                    "n": int(COUNTS.sum()), "r_Z": r, "f": f, "test": name,
                    "null_alpha_exact": null_sizes[name],
                    "cutoff_strict_gt": cutoffs[name], "power_exact": exact,
                    "power_monte_carlo": empirical,
                    "mc_se": float(np.sqrt(empirical * (1 - empirical) / trials)),
                    **comparison,
                    "qZ_attack": float(p[0]), "qX_attack": float(p[2]),
                    "trials": trials,
                })
            rows.append(dict(rows[-1], test="U4"))
    return rows


def _write_power_csv(rows, path):
    _write_csv(path, list(rows[0]), ([row[key] for key in rows[0]] for row in rows))


def save_power_results(rows, folder):
    _write_power_csv(rows, folder / "bb84_single_look_power.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, title, marker in (
        ("pooled", "Pooled count", "o"),
        ("U2", "Basis-grouped score (U2 = U4)", "s"),
    ):
        selected = [row for row in rows if row["r_Z"] == 0.5 and row["test"] == label]
        ax.plot([row["f"] for row in selected],
                [row["power_exact"] for row in selected], marker=marker, label=title)
    ax.axhline(ALPHA, ls="--", color="gray", alpha=0.7,
               label="5% false-alarm target")
    ax.set(xlabel="Interception probability f", ylabel="Detection power",
           title="Single-look BB84 control: n=100, known baselines, uniform Eve")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "bb84_single_look_power.png", dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--match-false-alarm", action="store_true",
        help="Export exact power with cutoff ties randomized to match the 5%% false-alarm rate",
    )
    args = parser.parse_args(argv)
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    if args.match_false_alarm:
        power_rows = calculate(match_false_alarm=True)
        _write_power_csv(power_rows, folder / "bb84_single_look_matched_power.csv")
    else:
        save_measurement_cases(folder)
        qber_rows = save_ideal_qber(folder)
        save_state_errors(folder)
        save_plot(qber_rows, folder)
        power_rows = calculate()
        save_power_results(power_rows, folder)
    print("Known baselines: qZ=0.002, qX=0.038, n=100 (25/state)")
    print("Exact null sizes: ", {
        row["test"]: round(row["null_alpha_exact"], 5)
        for row in power_rows if row["f"] == 0 and row["r_Z"] == 0.5
    })
    for r in R_VALUES if args.match_false_alarm else R_VALUES[:1]:
        print(f"r={r:g}: exact power by f")
        for f in F_VALUES:
            selected = [row for row in power_rows if row["r_Z"] == r and row["f"] == f]
            print(f"  f={f:6.3f}: pooled={selected[0]['power_exact']:.4f}; "
                  f"U2={selected[1]['power_exact']:.4f}; U4={selected[2]['power_exact']:.4f}")
    print(f"Results saved in {folder}")


if __name__ == "__main__":
    main()
