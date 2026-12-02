"""Editable QFT profiles, published settings, and alarm schedule construction."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


SWEEP_PROFILES = {
    "comparison": dict(
        block_qubits=(2, 4),
        attempts=(100,),
        noise_profiles=(("Erven reference", 0.002, 0.038),),  # name, q_z, q_x
        eve_z_probabilities=((0.1, 0.9),),  # One probability per Eve in each coalition.
        intercept_probabilities=(0.005, 0.01, 0.025),  # Per Eve, per signal and leg.
        redraw_probabilities=(1.0,),  # Per signal, including misses.
        target_false_alarm=0.05,
        gate_baseline="results/gate_baseline_hardware.json",
    ),
}

PUBLISHED_RESULTS = Path(__file__).resolve().parents[1] / "results/qft_readout_sweep"
MODES = ("ideal", "hardware_informed")
FIXED_LOOK_FRACTIONS = (0.25, 0.5, 1.0)
EXTENDED_SCHEDULE_STUDIES = ("stress", "mixed")
SETTING_FIELDS = (
    "setting_id", "study", "block_qubits", "attempts", "noise_name", "q_z", "q_x",
    "eve_count", "intercept_probability", "eve_z_probabilities", "redraw_probability",
    "confirmation",
)


# Apply the proposal's check-budget fractions to either checks or attempts.
def percentage_looks(horizon, percentages=FIXED_LOOK_FRACTIONS):
    values = np.ceil(horizon * np.asarray(percentages)).astype(int)
    return np.unique(np.clip(values, 1, horizon))


def random_looks(rng, trials, attempts, look_range=(2, 4)):
    """Sample the earlier decisions and pad shorter schedules with the cap."""
    fewest, most = look_range
    looks = np.full((trials, most), attempts, dtype=int)
    for row, count in zip(looks, rng.integers(fewest, most + 1, size=trials)):
        earlier = min(int(count), attempts) - 1
        if earlier > 0:
            row[:earlier] = np.sort(rng.choice(attempts - 1, earlier, replace=False) + 1)
    return looks


@dataclass(frozen=True)
class SweepSetting:
    """One physical setting shared by both readout modes."""

    study: str
    noise_name: str
    block_qubits: int
    attempts: int
    q_z: float
    q_x: float
    eve_z_probabilities: tuple[float, ...]
    intercept_probability: float
    redraw_probability: float
    confirmation: bool = False
    setting_id: str = field(init=False)

    def __post_init__(self):
        physical = (self.study, self.noise_name, *self.physical_parameters)
        digest = sha256(json.dumps(physical, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        object.__setattr__(self, "setting_id", f"setting-{digest[:20]}")

    @property
    def physical_parameters(self):
        # The label is kept in published IDs for reproducibility, but custom
        # profiles cannot use aliases to count the same physical setting twice.
        return (
            self.block_qubits, self.attempts, float(self.q_z), float(self.q_x),
            tuple(map(float, self.eve_z_probabilities)), float(self.intercept_probability),
            float(self.redraw_probability), self.schedule, "uniform_repeated_4bit",
        )

    @property
    def schedule(self):
        return "proposal_checks" if self.study == "proposal" else "attempts"

    @property
    def eve_count(self):
        return len(self.eve_z_probabilities)

    @property
    def calibration_name(self):
        family = "proposal" if self.study == "proposal" else "attempts"
        return ":".join(map(str, (
            family, self.block_qubits, self.attempts, float(self.q_z), float(self.q_x),
        )))

    def fields(self, *, compact=True):
        """Return the setting columns shared by manifests and result tables."""
        values = (
            self.setting_id, self.study, int(self.block_qubits), int(self.attempts),
            self.noise_name, float(self.q_z), float(self.q_x), self.eve_count,
            float(self.intercept_probability), json.dumps(
                self.eve_z_probabilities, separators=(",", ":") if compact else None,
            ),
            float(self.redraw_probability), bool(self.confirmation),
        )
        return dict(zip(SETTING_FIELDS, values))


def _published_settings():
    manifest = json.loads((PUBLISHED_RESULTS / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["settings"]
    settings = []
    for row in rows:
        fields = {key: value for key, value in row.items() if key not in ("setting_id", "eve_count")}
        fields["eve_z_probabilities"] = tuple(json.loads(fields["eve_z_probabilities"]))
        setting = SweepSetting(**fields)
        if (setting.setting_id != row["setting_id"] or setting.eve_count != row["eve_count"]
                or setting.study not in ("proposal", "stress", "mixed", "width")):
            raise ValueError("The published manifest contains an invalid published setting")
        settings.append(setting)
    if not settings or len(settings) != manifest["physical_settings"] or len({
        setting.setting_id for setting in settings
    }) != len(settings):
        raise ValueError("The published manifest has missing or duplicate settings")
    return settings


def group_settings(settings):
    """Group settings by calibration, with expensive groups scheduled first."""
    plans = {}
    for setting in settings:
        key = setting.calibration_name, setting.study in EXTENDED_SCHEDULE_STUDIES
        plans.setdefault(key, []).append(setting)
    # Preserve the original seed names for the published groups. Only a group
    # with both catalog types needs a suffix to separate its calibration.
    families_per_name = Counter(name for name, _ in plans)
    groups = {
        (name if families_per_name[name] == 1
         else f"{name}:{'extended' if extended else 'fixed'}"): members
        for (name, extended), members in plans.items()
    }
    return dict(sorted(groups.items(), key=lambda item: (
        item[1][0].block_qubits >= 8,
        len(item[1]) * item[1][0].block_qubits * item[1][0].attempts,
    ), reverse=True))


def build_settings(profile_name=None):
    """Expand the named profile or reproduce the published grid in saved order."""
    if profile_name is None:
        return _published_settings()

    profile = SWEEP_PROFILES[profile_name]
    settings = []
    for width, cap, (name, q_z, q_x), biases, intercept, redraw in product(
        profile["block_qubits"], profile["attempts"], profile["noise_profiles"],
        profile["eve_z_probabilities"], profile["intercept_probabilities"],
        profile["redraw_probabilities"],
    ):
        if type(width) is not int or width not in (1, 2, 4):
            raise ValueError("Custom block_qubits must be 1, 2, or 4")
        if type(cap) is not int or cap < 4:
            raise ValueError("The attempt cap must be an integer of at least four")
        if not (q_z >= 0 and q_x >= 0 and q_z + q_x <= 1):
            raise ValueError("Channel probabilities must be nonnegative and sum to at most one")
        if not biases or not all(0 <= p <= 1 for p in (*biases, intercept, redraw)):
            raise ValueError("Supply at least one Eve and keep Eve probabilities in [0, 1]")
        settings.append(SweepSetting("custom", name, width, cap, q_z, q_x,
                                     tuple(biases), intercept, redraw))
    if not settings or len(settings) != len({s.physical_parameters for s in settings}):
        raise ValueError("Sweep profiles must expand to at least one setting without duplicates")
    return settings
