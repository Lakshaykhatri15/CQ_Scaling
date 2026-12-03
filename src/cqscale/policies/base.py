"""Base class and shared helpers for all scaling policies."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


def ceil_to_servers(demand: float, mu: float) -> int:
    """Minimum servers to handle demand (capacity only, ρ < 1)."""
    if demand <= 0:
        return 1
    c = math.ceil(demand / mu)
    if demand >= c * mu:
        c += 1
    return max(1, c)


def clamp_target(target: int, min_instances: int = 1, max_instances: int = 500) -> int:
    return max(min_instances, min(target, max_instances))


class BasePolicy(ABC):
    """All scaling policies implement this interface."""

    @abstractmethod
    def decide(self, state: dict, forecast: dict | None) -> int:
        """Return the target number of server instances.

        Parameters
        ----------
        state : dict
            - "current_instances": int
            - "current_demand": float (requests/sec)
            - "mu": float (service rate per server)
            - "timestamp": datetime
            - "history": list[float]

        forecast : dict | None
            None for reactive policies. For predictive policies:
            - "point": float (median forecast)
            - "quantiles": dict[str, float]
            - "horizon": int

        Returns
        -------
        int
            Target number of instances (>= 1).
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Reset any internal state between runs."""
        pass
