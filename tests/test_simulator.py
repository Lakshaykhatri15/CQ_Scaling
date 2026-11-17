"""
Simulator invariant tests from the handoff:
1. Zero delay + perfect forecast -> zero violations
2. Cost = instance-time x price on a hand-calculated toy trace
3. Stable Erlang-C agrees with reference values (covered in test_erlang.py)
"""

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from cqscale.simulation.simulator import SimConfig, Simulator
from cqscale.policies.oracle import OraclePolicy
from cqscale.policies.static import StaticPolicy


def _make_trace(demands: list[float], interval_s: int = 60) -> pd.DataFrame:
    """Create a simple trace DataFrame from a list of per-interval request counts."""
    base = datetime(2024, 1, 1)
    rows = []
    for i, d in enumerate(demands):
        rows.append({
            "timestamp": base + timedelta(seconds=i * interval_s),
            "requests": d * interval_s,  # total requests in interval
        })
    return pd.DataFrame(rows)


class TestZeroDelayOracle:
    """Invariant 1: zero delay + oracle = zero violations."""

    def test_no_violations_with_oracle(self):
        # Simple trace: 100, 200, 300, 200, 100 rps
        demands_rps = [100.0, 200.0, 300.0, 200.0, 100.0]
        trace = _make_trace(demands_rps, interval_s=60)

        config = SimConfig(
            mu=100.0,
            slo_p95=1.0,  # generous SLO
            provisioning_delay_s=0,  # zero delay
            step_s=10,
            min_instances=1,
            price_per_server_hour=0.10,
        )

        sim = Simulator(config)
        state = sim.reset(trace)

        # The oracle gets the resampled demand array
        oracle = OraclePolicy(
            future_demand=sim._trace,
            mu=config.mu,
            delay_steps=0,  # zero delay
            buffer=0.05,  # small buffer for safety
        )

        for step_idx in range(sim.total_steps):
            state = sim.get_state()
            target = oracle.decide(state, None)
            result = sim.step(target)

        summary = sim.summarise()
        assert summary.violated_steps == 0, (
            f"Oracle with zero delay should have zero violations, got {summary.violated_steps}"
        )


class TestCostCalculation:
    """Invariant 2: cost = instance-time x price on a toy trace."""

    def test_static_cost_matches_manual(self):
        # 5 minutes of constant 150 rps, static at 2 servers (safely below capacity)
        demands_rps = [150.0] * 5  # 5 one-minute intervals
        trace = _make_trace(demands_rps, interval_s=60)

        config = SimConfig(
            mu=100.0,
            slo_p95=1.0,
            provisioning_delay_s=0,
            step_s=10,
            min_instances=1,
            price_per_server_hour=0.10,
            billing_granularity="per_second",
        )

        sim = Simulator(config)
        sim.reset(trace)

        policy = StaticPolicy(peak_demand=150.0, mu=100.0)  # ceil(150/100) = 2 servers

        for step_idx in range(sim.total_steps):
            state = sim.get_state()
            target = policy.decide(state, None)
            result = sim.step(target)

        summary = sim.summarise()

        # Manual calculation:
        # 5 minutes = 300 seconds = 30 steps of 10s each
        # Static at 2 servers (ceil(150/100) = 2)
        # Cost per step = 2 * (0.10 / 3600) * 10
        # Total = 30 * 2 * (0.10 / 3600) * 10
        expected_cost = 30 * 2 * (0.10 / 3600) * 10
        assert abs(summary.total_cost - expected_cost) < 1e-6, (
            f"Expected cost {expected_cost:.6f}, got {summary.total_cost:.6f}"
        )
        assert summary.total_steps == 30


class TestBasicSimulation:
    """Smoke tests for simulator operation."""

    def test_runs_without_error(self):
        demands = [50.0, 100.0, 150.0, 100.0, 50.0]
        trace = _make_trace(demands, interval_s=60)
        sim = Simulator()
        sim.reset(trace)

        for _ in range(sim.total_steps):
            sim.step(2)

        summary = sim.summarise()
        assert summary.total_steps > 0
        assert summary.total_cost > 0

    def test_dataframe_export(self):
        demands = [100.0, 200.0]
        trace = _make_trace(demands, interval_s=60)
        sim = Simulator()
        sim.reset(trace)

        for _ in range(sim.total_steps):
            sim.step(3)

        df = sim.results_to_dataframe()
        assert len(df) == sim.total_steps
        assert "demand" in df.columns
        assert "cost" in df.columns

    def test_provisioning_delay(self):
        """Servers requested now should not be active immediately with delay > 0."""
        demands = [500.0] * 3
        trace = _make_trace(demands, interval_s=60)

        config = SimConfig(
            mu=100.0,
            provisioning_delay_s=30,  # 3 steps of delay
            step_s=10,
        )
        sim = Simulator(config)
        sim.reset(trace)

        # Step 0: request 10 servers (only min_instances=1 active initially)
        result = sim.step(10)
        assert result.active_instances < 10, "Servers should not be active immediately with delay"
