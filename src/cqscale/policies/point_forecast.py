"""Point-Forecast Predictive policy (Policy 6)."""

from __future__ import annotations

import math

from .base import BasePolicy, clamp_target


class PointForecastPolicy(BasePolicy):
    """target = ceil(q50 * (1 + buffer) / mu) at horizon D.

    Uses only the median (point) forecast with a fixed safety buffer.
    """

    def __init__(self, buffer: float = 0.2, mu: float = 100.0) -> None:
        self._buffer = buffer
        self._mu = mu

    def decide(self, state: dict, forecast: dict | None) -> int:
        mu = state.get("mu", self._mu)

        if forecast is None:
            demand = state["current_demand"]
            target = math.ceil(demand * (1.0 + self._buffer) / mu)
            return clamp_target(max(1, target))

        point = forecast.get("point", 0.0)
        target = math.ceil(point * (1.0 + self._buffer) / mu)
        return clamp_target(max(1, target))
