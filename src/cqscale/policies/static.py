"""Static policy: always provision at a fixed number of servers."""

from __future__ import annotations

import math

from .base import BasePolicy


class StaticPolicy(BasePolicy):
    """
    Always provision at peak demand from the trace.

    This is the simplest baseline: provision enough servers for the
    maximum observed demand and never scale.
    """

    def __init__(self, peak_demand: float, mu: float):
        """
        Parameters
        ----------
        peak_demand : float
            Maximum expected requests/sec.
        mu : float
            Service rate per server (requests/sec).
        """
        self._target = max(1, math.ceil(peak_demand / mu))

    def decide(self, state: dict, forecast: dict | None) -> int:
        return self._target
