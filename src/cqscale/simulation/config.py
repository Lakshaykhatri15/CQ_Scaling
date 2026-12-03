"""SimConfig: all simulation parameters in one place, loadable from YAML."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class SimConfig:
    """Configuration for a single simulation run.

    Every constant used in the simulation logic comes from here.
    """

    # Server parameters
    mu: float = 100.0
    slo_p95: float = 0.3

    # Delay parameters
    provisioning_delay_s: int = 60
    detection_window_s: int = 60
    check_interval_s: int = 15

    # Cooldowns (seconds)
    cooldown_scale_up_s: int = 60
    cooldown_scale_down_s: int = 300

    # Billing
    billing_granularity: str = "per_second"
    min_billing_s: int = 60
    price_per_server_hour: float = 0.10

    # Simulation
    step_s: int = 10
    min_instances: int = 1
    capacity_only: bool = False

    # Reproducibility
    seed: int = 42

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.mu <= 0:
            raise ValueError(f"mu must be positive, got {self.mu}")
        if self.slo_p95 <= 0:
            raise ValueError(f"slo_p95 must be positive, got {self.slo_p95}")
        if self.provisioning_delay_s < 0:
            raise ValueError("provisioning_delay_s must be non-negative")
        if self.step_s <= 0:
            raise ValueError(f"step_s must be positive, got {self.step_s}")
        if self.min_instances < 1:
            raise ValueError(f"min_instances must be >= 1, got {self.min_instances}")
        if self.billing_granularity not in ("per_second", "per_hour"):
            raise ValueError(
                f"billing_granularity must be 'per_second' or 'per_hour', "
                f"got {self.billing_granularity}"
            )
        if self.min_billing_s < 0:
            raise ValueError("min_billing_s must be non-negative")
        if self.price_per_server_hour < 0:
            raise ValueError("price_per_server_hour must be non-negative")
        if self.cooldown_scale_up_s < 0:
            raise ValueError("cooldown_scale_up_s must be non-negative")
        if self.cooldown_scale_down_s < 0:
            raise ValueError("cooldown_scale_down_s must be non-negative")

    @property
    def delay_steps(self) -> int:
        """Provisioning delay in simulation steps (rounded up)."""
        d, r = divmod(self.provisioning_delay_s, self.step_s)
        return d + (1 if r else 0)

    @property
    def cooldown_scale_up_steps(self) -> int:
        d, r = divmod(self.cooldown_scale_up_s, self.step_s)
        return d + (1 if r else 0)

    @property
    def cooldown_scale_down_steps(self) -> int:
        d, r = divmod(self.cooldown_scale_down_s, self.step_s)
        return d + (1 if r else 0)

    @property
    def price_per_second(self) -> float:
        return self.price_per_server_hour / 3600.0

    def config_hash(self) -> str:
        """Deterministic hash for equality checks across policies."""
        d = asdict(self)
        raw = str(sorted(d.items()))
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimConfig:
        data = yaml.safe_load(Path(path).read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.dump(asdict(self), default_flow_style=False))
