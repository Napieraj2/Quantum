"""Deterministic manifest for the approved large QFT sweep; no execution."""

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product
import json


SEED_NAMESPACE = 20261122
SECRET_MODEL = "uniform_repeated_4bit"
MODES = ("ideal", "hardware_informed")
PROPOSAL_WIDTHS, WIDTH_EXTENSIONS = (2, 4), (1, 8, 16)
PROPOSAL_EVE_COUNTS, STRESS_EVE_COUNTS = (1, 2, 4), (1, 2, 4, 8, 16)
PROPOSAL_F, STRESS_F = (0.005, 0.01, 0.025), (0.005, 0.01, 0.025, 0.05)
PROPOSAL_P_Z, PROPOSAL_REDRAW = (0.1, 0.5, 0.9), (0.1, 1.0)
STRESS_CAPS = (20, 100, 200, 500)
PROPOSAL_SCHEDULE, ATTEMPT_SCHEDULE = "proposal_checks", "attempts"

# Ten distinct archived profiles; 2% higher X duplicates Erven.
NOISE_PROFILES = (
    ("No noise", 0.0, 0.0),
    ("Erven reference", 0.002, 0.038),
    ("1% mean, balanced", 0.01, 0.01),
    ("1% mean, higher X", 0.001, 0.019),
    ("1% mean, higher Z", 0.019, 0.001),
    ("2% mean, balanced", 0.02, 0.02),
    ("2% mean, higher Z", 0.038, 0.002),
    ("4% mean, balanced", 0.04, 0.04),
    ("4% mean, higher X", 0.004, 0.076),
    ("4% mean, higher Z", 0.076, 0.004),
)
ERVEN = ("Erven reference", 0.002, 0.038)
SWAPPED_ERVEN_NAME = "2% mean, higher Z"


def _digest(prefix, value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    return f"{prefix}-{sha256(data).hexdigest()[:20]}"


def _seed(identifier):
    data = f"{SEED_NAMESPACE}|{identifier}".encode()
    return int.from_bytes(sha256(data).digest()[:4], "big")


@dataclass(frozen=True)
class SweepSetting:
    """One physical setting; both detector modes share its simulated paths."""

    study: str
    noise_name: str
    block_qubits: int
    attempts: int
    q_z: float
    q_x: float
    eve_z_probabilities: tuple[float, ...]
    intercept_probability: float
    redraw_probability: float
    schedule: str
    confirmation: bool = False
    setting_id: str = field(init=False)
    group_id: str = field(init=False)
    seed: int = field(init=False)

    def __post_init__(self):
        assert self.study in ("proposal", "stress", "mixed", "width")
        assert self.eve_z_probabilities and self.attempts >= 4
        assert all(0 <= x <= 1 for x in self.eve_z_probabilities)
        assert 0 <= self.intercept_probability <= 1
        assert 0 <= self.redraw_probability <= 1
        physical = (
            self.study, self.noise_name, self.block_qubits, self.attempts,
            self.q_z, self.q_x, self.eve_z_probabilities,
            self.intercept_probability, self.redraw_probability,
            self.schedule, SECRET_MODEL,
        )
        group = (
            self.noise_name, self.block_qubits, self.attempts,
            self.q_z, self.q_x, self.schedule, SECRET_MODEL,
        )
        setting_id = _digest("setting", physical)
        object.__setattr__(self, "setting_id", setting_id)
        object.__setattr__(self, "group_id", _digest("ground", group))
        object.__setattr__(self, "seed", _seed(setting_id))

    @property
    def width(self):
        return self.block_qubits

    @property
    def eve_count(self):
        return len(self.eve_z_probabilities)

    def to_dict(self):
        result = asdict(self)
        result.update(width=self.width, eve_count=self.eve_count,
                      secret_model=SECRET_MODEL, modes=MODES)
        return result


def _make(study, noise, width, attempts, biases, intercept, redraw, schedule):
    name, q_z, q_x = noise
    return SweepSetting(
        study, name, width, attempts, q_z, q_x, tuple(biases),
        intercept, redraw, schedule,
    )


def _is_confirmation(s):
    return (
        s.study == "proposal" and s.block_qubits == 2
        and s.noise_name == SWAPPED_ERVEN_NAME and s.eve_count == 4
        and s.intercept_probability == 0.025
        and s.eve_z_probabilities == (0.1,) * 4
        and s.redraw_probability == 1.0
    ) or (
        s.study == "stress" and s.block_qubits == 2 and s.attempts == 200
        and s.eve_count in (4, 16) and s.intercept_probability == 0.025
    ) or (s.study == "mixed" and s.block_qubits == 2 and s.attempts == 100)


def build_settings():
    """Return the 1,251 approved physical settings in stable order."""
    settings = [
        _make("proposal", n, w, 100, (p,) * k, f, r, PROPOSAL_SCHEDULE)
        for w, n, k, f, p, r in product(
            PROPOSAL_WIDTHS, NOISE_PROFILES, PROPOSAL_EVE_COUNTS,
            PROPOSAL_F, PROPOSAL_P_Z, PROPOSAL_REDRAW,
        )
    ]
    settings += [
        _make("stress", ERVEN, w, cap, (0.0,) * k, f, 1.0, ATTEMPT_SCHEDULE)
        for w, k, f, cap in product(
            PROPOSAL_WIDTHS, STRESS_EVE_COUNTS, STRESS_F, STRESS_CAPS,
        )
    ]
    settings += [
        _make("mixed", ERVEN, w, cap, (0.1, 0.9), 0.025, 1.0,
              ATTEMPT_SCHEDULE)
        for w, cap in product(PROPOSAL_WIDTHS, STRESS_CAPS)
    ]
    settings += [
        _make("width", ERVEN, w, 100, (0.0,) * 4, 0.025, 1.0,
              ATTEMPT_SCHEDULE)
        for w in WIDTH_EXTENSIONS
    ]
    settings = [replace(s, confirmation=True) if _is_confirmation(s) else s
                for s in settings]
    assert len(settings) == len({s.setting_id for s in settings}) == 1_251
    assert sum(s.confirmation for s in settings) == 4
    assert len({s.group_id for s in settings}) == 31
    return settings


def confirmation_settings(settings=None):
    settings = build_settings() if settings is None else settings
    return [s for s in settings if s.confirmation]


def factorization(settings=None):
    settings = build_settings() if settings is None else settings
    result = {name: sum(s.study == name for s in settings)
              for name in ("proposal", "stress", "mixed", "width")}
    result.update(
        physical_settings=len(settings), modes=MODES,
        logical_cells=len(settings) * len(MODES),
        ground_state_groups=len({s.group_id for s in settings}),
        confirmation_settings=len(confirmation_settings(settings)),
    )
    return result
