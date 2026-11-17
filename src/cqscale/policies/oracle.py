"""Oracle policy: knows future demand perfectly (best-case reference)."""

from __future__ import annotations

import math

import numpy as np


from .base import BasePolicy


class OraclePolicy(BasePolicy):
    """
    Knows the entire future trace. Provisions exactly enough servers
    for the demand D steps ahead, accounting for provisioning delay.

    This is the theoretical best-case. No real policy can beat it.
    """

    def __init__(
        self,
        future_demand: np.ndarray,
        mu: float,
        delay_steps: int = 6,
        buffer: float = 0.0,
    ):
        """
        Parameters
        ----------
        future_demand : np.ndarray
            The full demand trace (requests/sec per step).
        mu : float
            Service rate per server.
        delay_steps : int
            Provisioning delay in steps. The oracle looks this far ahead.
        buffer : float
            Fractional buffer above exact need (0.0 = exact).
        """
        self._demand = future_demand
        self._mu = mu
        self._delay = delay_steps
        self._buffer = buffer
        self._step = 0

    def decide(self, state: dict, forecast: dict | None) -> int:
        # Look ahead by delay_steps. With delay=0, provision for current demand.
        idx = self._step + self._delay
        # Also consider demand at all steps from now to idx (cover the ramp)
        start = self._step
        end = min(idx + 1, len(self._demand))
        start = min(start, len(self._demand))

        if start < end:
            # Provision for the max demand across the lookahead window
            future_d = float(np.max(self._demand[start:end]))
        elif self._step < len(self._demand):
            future_d = float(self._demand[self._step])
        else:
            future_d = 0.0

        target = math.ceil(future_d * (1.0 + self._buffer) / self._mu)
        self._step += 1
        return max(1, target)

    def reset(self) -> None:
        self._step = 0
