"""Predictive fixed quantile policy (Policy 7, ablation reference)."""

from __future__ import annotations

import math

from .base import BasePolicy, clamp_target


class FixedQuantilePolicy(BasePolicy):
    """target = ceil(q_fixed / mu) at horizon D.

    Uses a fixed quantile (e.g. q90) from the forecast, no cost rule.
    """

    def __init__(self, quantile_key: str = "q90", mu: float = 100.0) -> None:
        self._qkey = quantile_key
        self._mu = mu

    def decide(self, state: dict, forecast: dict | None) -> int:
        mu = state.get("mu", self._mu)

        if forecast is None:
            demand = state["current_demand"]
            target = math.ceil(demand / mu)
            return clamp_target(max(1, target))

        quantiles = forecast.get("quantiles", {})
        q_val = quantiles.get(self._qkey, forecast.get("point", 0.0))
        target = math.ceil(q_val / mu)
        return clamp_target(max(1, target))
