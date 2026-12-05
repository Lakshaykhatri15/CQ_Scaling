"""CQ-Scale policy (Policy 8) — the proposed method."""

from __future__ import annotations

import math
import pandas as pd

from cqscale.forecasting.aci import ACI

from .base import BasePolicy, clamp_target


class CQScalePolicy(BasePolicy):
    """Cost-calibrated quantile autoscaling with ACI.

    Quantile level 1-alpha_t from ACI, starting level set by
    tau* = c_u / (c_u + c_o). Billing-aware scale-in and hysteresis.
    """

    def __init__(
        self,
        c_u: float = 1.0,
        c_o: float = 1.0,
        gamma: float = 0.01,
        mu: float = 100.0,
        billing_granularity: str = "per_second",
        hysteresis_up: int = 0,
        hysteresis_down: int = 0,
    ) -> None:
        self._c_u = c_u
        self._c_o = c_o
        tau_star = c_u / (c_u + c_o)
        target_alpha = 1.0 - tau_star
        self._aci = ACI(target_alpha=target_alpha, gamma=gamma)
        self._mu = mu
        self._billing = billing_granularity
        self._hyst_up = hysteresis_up
        self._hyst_down = hysteresis_down
        self._prev_target: int | None = None
        self._pending = {}
        self._observations = {}
        self._last_minute = None

    def decide(self, state: dict, forecast: dict | None) -> int:
        mu = state.get("mu", self._mu)
        demand = state["current_demand"]

        # A minute forecast is scored once, after its entire target minute.
        now = pd.Timestamp(state["timestamp"]) if "timestamp" in state else None
        if now is not None:
            minute = now.floor(f"{forecast.get('interval_s', 60) if forecast else 60}s")
            if self._last_minute is not None and minute > self._last_minute:
                prior = self._last_minute
                values = self._observations.pop(prior, [])
                q = self._pending.pop(prior, None)
                if q is not None and values:
                    self._aci.update(sum(values) / len(values) > q)
            self._last_minute = minute
            self._observations.setdefault(minute, []).append(demand)
        if forecast is not None and "quantiles" in forecast:
            q_demand = self._aci.interpolate_quantile(forecast["quantiles"])
        else:
            q_demand = demand

        raw_target = math.ceil(q_demand / mu) if q_demand > 0 else 1

        if self._prev_target is not None:
            if raw_target > self._prev_target:
                target = max(raw_target, self._prev_target + 1 + self._hyst_up)
            elif raw_target < self._prev_target:
                diff = self._prev_target - raw_target
                if diff > self._hyst_down:
                    target = raw_target
                else:
                    target = self._prev_target
            else:
                target = raw_target
        else:
            target = raw_target

        self._prev_target = clamp_target(target)

        if forecast is not None and "target_timestamp" in forecast and now is not None:
            target_minute = pd.Timestamp(forecast["target_timestamp"])
            if target_minute >= minute:
                self._pending.setdefault(target_minute, q_demand)

        return self._prev_target

    @property
    def aci(self) -> ACI:
        return self._aci

    def reset(self) -> None:
        self._aci.reset()
        self._prev_target = None
        self._pending.clear()
        self._observations.clear()
        self._last_minute = None
