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
        self._frozen_growth = None
        self._growth_history: list[float] = []
        self._demand_buffer: list[float] = []

    def calibrate(self, demand, lag_steps: int) -> None:
        """Freeze growth quantile from an explicitly supplied calibration window."""
        values = np.asarray(demand, dtype=float)
        if lag_steps < 0 or not len(values):
            raise ValueError("Invalid calibration window or delay")
        if lag_steps == 0:
            self._frozen_growth = 1.0
            return
        past, current = values[:-lag_steps], values[lag_steps:]
        valid = past > 0
        ratios = np.clip(current[valid] / past[valid], self._clip_low, self._clip_high)
        self._frozen_growth = float(np.quantile(ratios, self._tau)) if len(ratios) else 1.0

    def decide(self, state: dict, forecast: dict | None) -> int:
        demand = state["current_demand"]
        mu = state.get("mu", self._mu)

        if self._frozen_growth is not None:
            return clamp_target(max(1, math.ceil(demand * self._frozen_growth / mu)))

        self._demand_buffer.append(demand)

        lag = state.get("delay_steps", self._delay_min)
        if len(self._demand_buffer) > lag:
            past_demand = self._demand_buffer[-lag - 1]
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
