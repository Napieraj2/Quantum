"""Editable profiles and the published settings for the paired QFT sweep."""

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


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
        physical = (
            self.study, self.noise_name, self.block_qubits, self.attempts,
            self.q_z, self.q_x, self.eve_z_probabilities, self.intercept_probability,
            self.redraw_probability, self.schedule, "uniform_repeated_4bit",
        )
        digest = sha256(json.dumps(physical, separators=(",", ":"), allow_nan=False).encode())
        object.__setattr__(self, "setting_id", f"setting-{digest.hexdigest()[:20]}")

    @property
    def schedule(self):
        return "proposal_checks" if self.study == "proposal" else "attempts"

    @property
    def eve_count(self):
        return len(self.eve_z_probabilities)


def _published_settings():
    rows = json.loads((PUBLISHED_RESULTS / "manifest.json").read_text(encoding="utf-8"))["settings"]
    settings = []
    for row in rows:
        fields = {key: value for key, value in row.items() if key not in ("setting_id", "eve_count")}
        fields["eve_z_probabilities"] = tuple(json.loads(fields["eve_z_probabilities"]))
        setting = SweepSetting(**fields)
        if setting.setting_id != row["setting_id"] or setting.study == "custom":
            raise ValueError("The published manifest contains an invalid published setting")
        settings.append(setting)
    return settings


def build_settings(profile_name=None):
    """Expand the named profile or reproduce the published grid in saved order."""
    if profile_name is None:
        return _published_settings()

    profile = SWEEP_PROFILES[profile_name]
    cases = product(
        profile["block_qubits"], profile["attempts"], profile["noise_profiles"],
        profile["eve_z_probabilities"], profile["intercept_probabilities"],
        profile["redraw_probabilities"],
    )
    settings = []
    for width, cap, (name, q_z, q_x), biases, intercept, redraw in cases:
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
    if not settings or len(settings) != len({s.setting_id for s in settings}):
        raise ValueError("Sweep profiles must expand to at least one setting without duplicates")
    return settings
