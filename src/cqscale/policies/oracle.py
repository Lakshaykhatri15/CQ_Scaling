"""Oracle policy: knows future demand perfectly (best-case reference)."""

from __future__ import annotations

import math

import numpy as np

from cqscale.simulation.config import SimConfig
from cqscale.simulation.erlang import p95_response_time

from .base import BasePolicy


def _servers_for_slo(demand: float, mu: float, slo_p95: float) -> int:
    """Find the minimum number of servers to meet the SLO for a given demand."""
    if demand <= 0:
        return 1
    c_min = max(1, math.ceil(demand / mu))
    for c in range(c_min, c_min + 50):
        p95 = p95_response_time(demand, mu, c)
        if p95 <= slo_p95:
            return c
    return c_min + 50


class OraclePolicy(BasePolicy):
    """Knows the entire future trace. Provisions exactly enough servers
    for the demand D steps ahead, sized to meet the SLO via Erlang-C.

    This is the theoretical best-case. No real policy can beat it.
    """

    def __init__(
        self,
        future_demand: np.ndarray,
        config: SimConfig,
        config_hash: str | None = None,
    ):
        self._demand = future_demand
        self._config = config
        self._mu = config.mu
        self._delay = config.delay_steps
        self._slo = config.slo_p95
        self._capacity_only = config.capacity_only
        self._step = 0
        if config_hash is not None:
            assert config.config_hash() == config_hash, (
                f"Oracle config hash mismatch: {config.config_hash()} != {config_hash}"
            )

    def decide(self, state: dict, forecast: dict | None) -> int:
        start = self._step
        idx = self._step + self._delay
        end = min(idx + 1, len(self._demand))
        start = min(start, len(self._demand))

        if start < end:
            future_d = float(np.max(self._demand[start:end]))
        elif self._step < len(self._demand):
            future_d = float(self._demand[self._step])
        else:
            future_d = 0.0

        if self._capacity_only:
            c = math.ceil(future_d / self._mu)
            if future_d >= c * self._mu:
                c += 1
            target = max(1, c)
        else:
            target = _servers_for_slo(future_d, self._mu, self._slo)

        self._step += 1
        return target

    def reset(self) -> None:
        self._step = 0
