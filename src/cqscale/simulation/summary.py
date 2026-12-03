"""RunSummary: aggregate metrics from a simulation run, with JSON export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class RunSummary:
    """Aggregate metrics for a full simulation run."""

    total_cost: float = 0.0
    total_steps: int = 0
    violated_steps: int = 0
    violation_rate: float = 0.0
    mean_utilisation: float = 0.0
    total_scaling_actions: int = 0
    max_instances: int = 0
    mean_instances: float = 0.0
    total_server_seconds: float = 0.0
    unserved_demand: float = 0.0
    oracle_cost: float | None = None
    cost_ratio_to_oracle: float | None = None

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> RunSummary:
        data = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
