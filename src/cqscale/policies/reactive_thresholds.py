"""Reactive thresholds policy (Policy 4, optional reference)."""

from __future__ import annotations

from .base import BasePolicy, clamp_target


class ReactiveThresholds(BasePolicy):
    """Add one server above upper threshold; remove one below lower.

    Uses averaged utilisation from recent history.
    """

    def __init__(
        self,
        upper_threshold: float = 0.8,
        lower_threshold: float = 0.3,
    ) -> None:
        self._upper = upper_threshold
        self._lower = lower_threshold

    def decide(self, state: dict, forecast: dict | None) -> int:
        mu = state["mu"]
        current = state["current_instances"]
        history = state.get("history", [])

        if not history:
            demand = state["current_demand"]
        else:
            demand = sum(history) / len(history)

        capacity = current * mu
        util = demand / capacity if capacity > 0 else 1.0

        if util > self._upper:
            target = current + 1
        elif util < self._lower and current > 1:
            target = current - 1
        else:
            target = current

        return clamp_target(target)
