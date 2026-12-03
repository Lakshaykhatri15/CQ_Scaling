"""Cost-Calibrated Reactive policy (Policy 5) — no-predictor cost rule."""

from __future__ import annotations

import math

import numpy as np

from .base import BasePolicy, clamp_target


class CostCalibratedReactive(BasePolicy):
    """Uses tau* quantile of demand growth over the last D minutes.

    Growth ratio r_t = demand(t) / demand(t-D), clipped to [0.5, 5.0].
    The tau* quantile of these ratios gives the growth factor g.
    target = ceil(current_demand * g / mu).

    Per interfaces.md Section 5.
    """

    def __init__(
        self,
        tau_star: float = 0.8,
        delay_minutes: int = 1,
        mu: float = 100.0,
        growth_clip_low: float = 0.5,
        growth_clip_high: float = 5.0,
    ) -> None:
        self._tau = tau_star
        self._delay_min = delay_minutes
        self._mu = mu
        self._clip_low = growth_clip_low
        self._clip_high = growth_clip_high
        self._growth_history: list[float] = []
        self._demand_buffer: list[float] = []

    def decide(self, state: dict, forecast: dict | None) -> int:
        demand = state["current_demand"]
        mu = state.get("mu", self._mu)

        self._demand_buffer.append(demand)

        if len(self._demand_buffer) > self._delay_min:
            past_demand = self._demand_buffer[-self._delay_min - 1]
            if past_demand > 0:
                ratio = demand / past_demand
                ratio = max(self._clip_low, min(self._clip_high, ratio))
                self._growth_history.append(ratio)

        if not self._growth_history:
            g = 1.0
        else:
            g = float(np.quantile(self._growth_history, self._tau))

        target = math.ceil(demand * g / mu)
        return clamp_target(max(1, target))

    def reset(self) -> None:
        self._growth_history = []
        self._demand_buffer = []
