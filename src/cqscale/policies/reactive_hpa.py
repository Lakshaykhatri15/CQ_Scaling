"""Tuned Reactive / HPA policy (Policy 3)."""

from __future__ import annotations

import math

from .base import BasePolicy, clamp_target


class ReactiveHPA(BasePolicy):
    """HPA-style reactive autoscaler.

    desired = ceil(current_servers * averaged_utilisation / target_utilisation)
    Averaged over the detection window from recent history.
    """

    def __init__(self, target_utilisation: float = 0.7) -> None:
        self._target_util = target_utilisation

    def decide(self, state: dict, forecast: dict | None) -> int:
        mu = state["mu"]
        current = state["current_instances"]
        history = state.get("history", [])

        if not history:
            demand = state["current_demand"]
        else:
            demand = sum(history) / len(history)

        if demand <= 0:
            return 1

        capacity = current * mu
        avg_util = demand / capacity if capacity > 0 else 1.0

        desired = math.ceil(current * avg_util / self._target_util)
        return clamp_target(desired)
