"""Base class for all scaling policies."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BasePolicy(ABC):
    """All scaling policies implement this interface."""

    @abstractmethod
    def decide(self, state: dict, forecast: dict | None) -> int:
        """
        Given the current state and an optional forecast,
        return the target number of server instances.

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
