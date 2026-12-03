"""
Phase 2 simulator tests.

Covers: toy trace hand-calculated, zero-delay oracle invariant, cost invariants,
billing rules (per-second 60s min, per-hour), cooldowns, capacity-only mode,
Erlang-C reference values, rho>=1 handling, Oracle SLO sizing,
config equality assertion, CSV/JSON output, interrupted runs.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from cqscale.policies.oracle import OraclePolicy, _servers_for_slo
from cqscale.policies.static import StaticPolicy
from cqscale.simulation.billing import (
    compute_server_lifetime_cost,
    per_hour_cost,
    per_second_cost,
)
from cqscale.simulation.config import SimConfig
from cqscale.simulation.erlang import erlang_c
from cqscale.simulation.simulator import Simulator
from cqscale.simulation.summary import RunSummary

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #


def _make_trace(demands_rps: list[float], interval_s: int = 10) -> pd.DataFrame:
    """Create a trace where each row is one simulator step (interval_s seconds).

    demands_rps: requests-per-second for each step.
    The 'requests' column holds total requests in the interval.
    """
    base = datetime(2024, 1, 1)
    rows = []
    for i, rps in enumerate(demands_rps):
        rows.append({
            "timestamp": base + timedelta(seconds=i * interval_s),
            "requests": rps * interval_s,
        })
    return pd.DataFrame(rows)


def _make_minute_trace(demands_rps: list[float]) -> pd.DataFrame:
    """Create a minute-level trace from per-second demand values."""
    base = datetime(2024, 1, 1)
    rows = []
    for i, rps in enumerate(demands_rps):
        rows.append({
            "timestamp": base + timedelta(seconds=i * 60),
            "requests": rps * 60,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ #
# 1. Toy trace — hand-calculated capacity-only test (Row 9)
# ------------------------------------------------------------------ #


class TestToyTraceCapacityOnly:
    """5-step toy trace: λ = [8, 8, 25, 25, 8] rps, μ = 10/server.

    Zero delay, capacity_only=True, no cooldowns.
    With a perfect policy that provisions ceil(λ/μ):
      Step 0: λ=8, need ceil(0.8)=1, active=1, ρ=0.8, no violation
      Step 1: λ=8, need 1, active=1, ρ=0.8, no violation
      Step 2: λ=25, need ceil(2.5)=3, active=3, ρ=25/30=0.833, no violation
      Step 3: λ=25, need 3, active=3, ρ=0.833, no violation
      Step 4: λ=8, need 1, active=1, ρ=0.8, no violation
    Total server-steps: 1+1+3+3+1 = 9
    Total server-seconds: 9 * 10 = 90
    Cost: 90 * (0.10/3600) = 0.0025
    """

    def setup_method(self):
        self.demands = [8.0, 8.0, 25.0, 25.0, 8.0]
        self.config = SimConfig(
            mu=10.0,
            slo_p95=1.0,
            provisioning_delay_s=0,
            step_s=10,
            min_instances=1,
            capacity_only=True,
            billing_granularity="per_second",
            min_billing_s=0,
            price_per_server_hour=0.10,
            cooldown_scale_up_s=0,
            cooldown_scale_down_s=0,
        )
        self.trace = _make_trace(self.demands, interval_s=10)

    def test_per_step_servers(self):
        sim = Simulator(self.config)
        sim.reset(self.trace)
        expected_active = [1, 1, 3, 3, 1]

        for i in range(5):
            target = math.ceil(self.demands[i] / self.config.mu)
            result = sim.step(target)
            assert result.active_instances == expected_active[i], (
                f"Step {i}: expected {expected_active[i]} active, got {result.active_instances}"
            )

    def test_no_violations(self):
        sim = Simulator(self.config)
        sim.reset(self.trace)
        for i in range(5):
            target = math.ceil(self.demands[i] / self.config.mu)
            result = sim.step(target)
            assert not result.slo_violated, f"Step {i} should not violate"

    def test_cost_exact(self):
        sim = Simulator(self.config)
        sim.reset(self.trace)
        for i in range(5):
            target = math.ceil(self.demands[i] / self.config.mu)
            sim.step(target)
        summary = sim.summarise()
        expected_cost = 90 * (0.10 / 3600)
        assert abs(summary.total_cost - expected_cost) < 1e-10, (
            f"Expected {expected_cost}, got {summary.total_cost}"
        )

    def test_total_server_seconds(self):
        sim = Simulator(self.config)
        sim.reset(self.trace)
        for i in range(5):
            target = math.ceil(self.demands[i] / self.config.mu)
            sim.step(target)
        summary = sim.summarise()
        assert summary.total_server_seconds == 90.0

    def test_utilisation_step0(self):
        sim = Simulator(self.config)
        sim.reset(self.trace)
        result = sim.step(1)
        assert abs(result.utilisation - 0.8) < 1e-6


# ------------------------------------------------------------------ #
# 2. Toy trace with provisioning delay
# ------------------------------------------------------------------ #


class TestToyTraceWithDelay:
    """Trace with delay = 20s (2 steps). Start with 1 server.

    λ = [8, 8, 25, 25, 8], μ=10.
    Step 0: λ=8, target=1, active=1. ρ=0.8. OK.
    Step 1: λ=8, target=1, active=1. ρ=0.8. OK.
    Step 2: λ=25, target=3, active=1 (request 2 more, arrive at step 4). ρ=2.5. VIOLATION.
    Step 3: λ=25, target=3, active=1 (pending). ρ=2.5. VIOLATION.
    Step 4: λ=8, target=1, active=3 (delayed servers arrive). ρ=8/30=0.27. OK.
    """

    def test_delay_causes_violations(self):
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=20,
            step_s=10, min_instances=1, capacity_only=True,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
        )
        demands = [8.0, 8.0, 25.0, 25.0, 8.0]
        trace = _make_trace(demands, interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)

        targets = [1, 1, 3, 3, 1]
        violations = []
        for i in range(5):
            result = sim.step(targets[i])
            violations.append(result.slo_violated)

        assert violations == [False, False, True, True, False]


# ------------------------------------------------------------------ #
# 3. Zero delay + Oracle = zero violations (Invariant A)
# ------------------------------------------------------------------ #


class TestZeroDelayOracle:
    """Zero delay + Oracle → zero violations on any achievable trace."""

    def test_no_violations_capacity_only(self):
        demands_rps = [100.0, 200.0, 300.0, 200.0, 100.0]
        trace = _make_minute_trace(demands_rps)
        config = SimConfig(
            mu=100.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1,
            price_per_server_hour=0.10, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            min_billing_s=0,
        )
        sim = Simulator(config)
        state = sim.reset(trace)
        oracle = OraclePolicy(
            future_demand=sim._trace, config=config,
            config_hash=config.config_hash(),
        )
        for _ in range(sim.total_steps):
            state = sim.get_state()
            target = oracle.decide(state, None)
            sim.step(target)

        summary = sim.summarise()
        assert summary.violated_steps == 0

    def test_no_violations_with_erlang(self):
        demands_rps = [100.0, 200.0, 300.0, 200.0, 100.0]
        trace = _make_minute_trace(demands_rps)
        config = SimConfig(
            mu=100.0, slo_p95=0.3, provisioning_delay_s=0,
            step_s=10, min_instances=1,
            price_per_server_hour=0.10, capacity_only=False,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            min_billing_s=0,
        )
        sim = Simulator(config)
        state = sim.reset(trace)
        oracle = OraclePolicy(
            future_demand=sim._trace, config=config,
        )
        for _ in range(sim.total_steps):
            state = sim.get_state()
            target = oracle.decide(state, None)
            sim.step(target)

        summary = sim.summarise()
        assert summary.violated_steps == 0


# ------------------------------------------------------------------ #
# 4. Cost = server-seconds × price (Invariant B)
# ------------------------------------------------------------------ #


class TestCostInvariant:
    """Cost equals total server-seconds × price (per_second, min_billing=0)."""

    def test_static_cost_matches_manual(self):
        demands_rps = [150.0] * 5
        trace = _make_minute_trace(demands_rps)
        config = SimConfig(
            mu=100.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1,
            price_per_server_hour=0.10,
            billing_granularity="per_second", min_billing_s=0,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            capacity_only=True,
        )
        sim = Simulator(config)
        sim.reset(trace)
        policy = StaticPolicy(peak_demand=150.0, mu=100.0)

        for _ in range(sim.total_steps):
            state = sim.get_state()
            target = policy.decide(state, None)
            sim.step(target)

        summary = sim.summarise()
        expected_cost = summary.total_server_seconds * (0.10 / 3600)
        assert abs(summary.total_cost - expected_cost) < 1e-6


# ------------------------------------------------------------------ #
# 5. Billing tests (Row 10)
# ------------------------------------------------------------------ #


class TestBillingPerSecond:
    """Per-second billing with 60s minimum."""

    def test_server_running_10s_billed_60s(self):
        cost = per_second_cost(
            active_seconds=10.0,
            min_billing_s=60,
            price_per_second=0.10 / 3600,
        )
        expected = 60 * (0.10 / 3600)
        assert abs(cost - expected) < 1e-10

    def test_server_running_120s_billed_120s(self):
        cost = per_second_cost(
            active_seconds=120.0,
            min_billing_s=60,
            price_per_second=0.10 / 3600,
        )
        expected = 120 * (0.10 / 3600)
        assert abs(cost - expected) < 1e-10

    def test_zero_seconds_billed_minimum(self):
        cost = per_second_cost(
            active_seconds=0.0,
            min_billing_s=60,
            price_per_second=0.10 / 3600,
        )
        expected = 60 * (0.10 / 3600)
        assert abs(cost - expected) < 1e-10

    def test_lifetime_cost_with_minimum(self):
        cost = compute_server_lifetime_cost(
            start_step=0, stop_step=1, total_steps=100,
            step_s=10, billing_granularity="per_second",
            min_billing_s=60, price_per_server_hour=0.10,
        )
        expected = 60 * (0.10 / 3600)
        assert abs(cost - expected) < 1e-10


class TestBillingPerHour:
    """Per-hour billing: stopped before hour ends → billed full hour."""

    def test_server_stopped_at_20min(self):
        cost = per_hour_cost(
            active_seconds=20 * 60,
            price_per_server_hour=0.10,
        )
        assert abs(cost - 0.10) < 1e-10

    def test_server_running_exactly_1_hour(self):
        cost = per_hour_cost(
            active_seconds=3600.0,
            price_per_server_hour=0.10,
        )
        assert abs(cost - 0.10) < 1e-10

    def test_server_running_61_minutes(self):
        cost = per_hour_cost(
            active_seconds=61 * 60,
            price_per_server_hour=0.10,
        )
        assert abs(cost - 0.20) < 1e-10

    def test_lifetime_per_hour(self):
        cost = compute_server_lifetime_cost(
            start_step=0, stop_step=120, total_steps=1000,
            step_s=10, billing_granularity="per_hour",
            min_billing_s=60, price_per_server_hour=0.10,
        )
        assert abs(cost - 0.10) < 1e-10


# ------------------------------------------------------------------ #
# 6. Cooldown tests (Row 10)
# ------------------------------------------------------------------ #


class TestCooldowns:
    """Cooldowns prevent rapid oscillation."""

    def test_scale_up_cooldown(self):
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=30, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        demands = [10.0, 20.0, 30.0, 40.0, 50.0]
        trace = _make_trace(demands, interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)

        targets = [1, 2, 3, 4, 5]
        actives = []
        for i in range(5):
            result = sim.step(targets[i])
            actives.append(result.active_instances)

        assert actives[0] == 1
        assert actives[1] == 2
        assert actives[2] == 2, "Should be blocked by cooldown"

    def test_scale_down_cooldown(self):
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=30,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        demands = [45.0, 25.0, 15.0, 5.0, 5.0]
        trace = _make_trace(demands, interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)

        targets = [5, 3, 2, 1, 1]
        actives = []
        for i in range(5):
            result = sim.step(targets[i])
            actives.append(result.active_instances)

        assert actives[0] == 5
        assert actives[1] == 3
        assert actives[2] == 3, "Should be blocked by scale-down cooldown (30s = 3 steps)"
        assert actives[3] == 3, "Still blocked by cooldown"
        assert actives[4] == 1, "Cooldown expired, can scale down"


# ------------------------------------------------------------------ #
# 7. Erlang-C reference values (Row 11)
# ------------------------------------------------------------------ #


class TestErlangCReference:
    """Erlang-C wait probability for c = 1, 5, 10, 50 at several loads."""

    @pytest.mark.parametrize("c,A,expected_low,expected_high", [
        (1, 0.5, 0.45, 0.55),
        (1, 0.9, 0.85, 0.95),
        (5, 3.0, 0.10, 0.30),
        (5, 4.5, 0.55, 0.80),
        (10, 7.0, 0.10, 0.30),
        (10, 9.0, 0.60, 0.80),
        (50, 40.0, 0.05, 0.15),
        (50, 48.0, 0.60, 0.95),
    ])
    def test_erlang_c_in_range(self, c, A, expected_low, expected_high):
        result = erlang_c(c, A)
        assert expected_low <= result <= expected_high, (
            f"C({c},{A}) = {result}, expected in [{expected_low}, {expected_high}]"
        )


class TestRhoGeq1:
    """ρ ≥ 1 returns violation without calling Erlang-C."""

    def test_overloaded_step_is_violation(self):
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=False,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        demands = [100.0, 100.0]
        trace = _make_trace(demands, interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)
        result = sim.step(1)
        assert result.slo_violated
        assert result.p95_latency == float("inf")

    def test_erlang_not_called_when_overloaded(self):
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=False,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        demands = [100.0, 100.0]
        trace = _make_trace(demands, interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)

        with patch("cqscale.simulation.simulator.p95_response_time") as mock_p95:
            sim.step(1)
            mock_p95.assert_not_called()


# ------------------------------------------------------------------ #
# 8. Oracle sizes for SLO (Row 12)
# ------------------------------------------------------------------ #


class TestOracleSLO:
    """Oracle sizes for SLO, not just capacity."""

    def test_oracle_slo_sizing(self):
        demand = 950.0
        mu = 100.0
        slo = 0.3
        c_capacity = math.ceil(demand / mu)
        c_slo = _servers_for_slo(demand, mu, slo)
        assert c_slo >= c_capacity, "SLO sizing must be >= capacity sizing"

    def test_oracle_zero_delay_no_violations(self):
        demands_rps = [500.0, 800.0, 950.0, 300.0, 100.0]
        trace = _make_minute_trace(demands_rps)
        config = SimConfig(
            mu=100.0, slo_p95=0.3, provisioning_delay_s=0,
            step_s=10, min_instances=1,
            price_per_server_hour=0.10,
            capacity_only=False,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            min_billing_s=0,
        )
        sim = Simulator(config)
        sim.reset(trace)
        oracle = OraclePolicy(future_demand=sim._trace, config=config)
        for _ in range(sim.total_steps):
            state = sim.get_state()
            target = oracle.decide(state, None)
            sim.step(target)
        summary = sim.summarise()
        assert summary.violated_steps == 0


# ------------------------------------------------------------------ #
# 9. Config equality assertion
# ------------------------------------------------------------------ #


class TestConfigEquality:
    """Oracle's config hash must equal the simulator's."""

    def test_config_hash_match(self):
        config = SimConfig(mu=100.0, slo_p95=0.3)
        h = config.config_hash()
        OraclePolicy(
            future_demand=np.array([100.0]),
            config=config,
            config_hash=h,
        )

    def test_config_hash_mismatch_raises(self):
        config = SimConfig(mu=100.0, slo_p95=0.3)
        with pytest.raises(AssertionError, match="config hash mismatch"):
            OraclePolicy(
                future_demand=np.array([100.0]),
                config=config,
                config_hash="wrong_hash",
            )


# ------------------------------------------------------------------ #
# 10. Config validation
# ------------------------------------------------------------------ #


class TestSimConfigValidation:
    def test_negative_mu_raises(self):
        with pytest.raises(ValueError, match="mu must be positive"):
            SimConfig(mu=-1.0)

    def test_bad_billing_raises(self):
        with pytest.raises(ValueError, match="billing_granularity"):
            SimConfig(billing_granularity="per_minute")

    def test_yaml_roundtrip(self, tmp_path):
        config = SimConfig(mu=200.0, slo_p95=0.5, provisioning_delay_s=120)
        path = tmp_path / "config.yaml"
        config.to_yaml(path)
        loaded = SimConfig.from_yaml(path)
        assert loaded.mu == 200.0
        assert loaded.slo_p95 == 0.5
        assert loaded.provisioning_delay_s == 120

    def test_delay_steps_rounds_up(self):
        config = SimConfig(provisioning_delay_s=25, step_s=10)
        assert config.delay_steps == 3


# ------------------------------------------------------------------ #
# 11. CSV and JSON output
# ------------------------------------------------------------------ #


class TestOutputFiles:
    """Per-step CSV and per-run JSON are written for every run."""

    def test_csv_output(self, tmp_path):
        demands_rps = [10.0, 20.0, 10.0]
        trace = _make_trace(demands_rps, interval_s=10)
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        csv_path = tmp_path / "steps.csv"
        sim = Simulator(config)
        policy = StaticPolicy(peak_demand=20.0, mu=10.0)
        sim.run(trace, policy, csv_path=csv_path)

        assert csv_path.exists()
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3
        assert "demand" in rows[0]
        assert "slo_violated" in rows[0]

    def test_json_summary(self, tmp_path):
        demands_rps = [10.0, 20.0, 10.0]
        trace = _make_trace(demands_rps, interval_s=10)
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        json_path = tmp_path / "summary.json"
        sim = Simulator(config)
        policy = StaticPolicy(peak_demand=20.0, mu=10.0)
        sim.run(trace, policy, json_path=json_path)

        assert json_path.exists()
        data = json.loads(json_path.read_text())
        assert "total_cost" in data
        assert "violation_rate" in data
        assert data["total_steps"] == 3

    def test_streaming_csv_partial_on_interrupt(self, tmp_path):
        """Partial CSV exists and is readable if run is interrupted."""
        demands_rps = [10.0] * 10
        trace = _make_trace(demands_rps, interval_s=10)
        config = SimConfig(
            mu=10.0, slo_p95=1.0, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        csv_path = tmp_path / "partial.csv"
        sim = Simulator(config)
        sim.reset(trace)
        sim.enable_streaming_csv(csv_path)

        for i in range(5):
            sim.step(1)
            if i == 2:
                break

        sim._close_csv()

        assert csv_path.exists()
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3


# ------------------------------------------------------------------ #
# 12. Summary JSON roundtrip
# ------------------------------------------------------------------ #


class TestSummaryRoundtrip:
    def test_json_roundtrip(self, tmp_path):
        s = RunSummary(
            total_cost=1.23, total_steps=100,
            violated_steps=5, violation_rate=0.05,
            mean_utilisation=0.7, total_scaling_actions=10,
            max_instances=8, mean_instances=4.5,
            total_server_seconds=4500.0, unserved_demand=0.0,
        )
        path = tmp_path / "summary.json"
        s.to_json(path)
        loaded = RunSummary.from_json(path)
        assert loaded.total_cost == s.total_cost
        assert loaded.total_steps == s.total_steps


# ------------------------------------------------------------------ #
# 13. Capacity-only mode flag
# ------------------------------------------------------------------ #


class TestCapacityOnlyMode:
    """capacity_only=True uses only ρ≥1 as the violation rule."""

    def test_no_violation_at_high_util(self):
        config = SimConfig(
            mu=100.0, slo_p95=0.01, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        trace = _make_trace([95.0, 95.0], interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)
        result = sim.step(1)
        assert not result.slo_violated

    def test_violation_when_overloaded(self):
        config = SimConfig(
            mu=100.0, slo_p95=0.01, provisioning_delay_s=0,
            step_s=10, min_instances=1, capacity_only=True,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        trace = _make_trace([150.0, 150.0], interval_s=10)
        sim = Simulator(config)
        sim.reset(trace)
        result = sim.step(1)
        assert result.slo_violated


# ------------------------------------------------------------------ #
# 14. DataFrame export
# ------------------------------------------------------------------ #


class TestDataFrameExport:
    def test_columns_and_length(self):
        demands = [100.0, 200.0]
        trace = _make_minute_trace(demands)
        config = SimConfig(
            mu=100.0, provisioning_delay_s=0, step_s=10,
            capacity_only=True, cooldown_scale_up_s=0,
            cooldown_scale_down_s=0, min_billing_s=0,
        )
        sim = Simulator(config)
        sim.reset(trace)
        for _ in range(sim.total_steps):
            sim.step(3)
        df = sim.results_to_dataframe()
        assert len(df) == sim.total_steps
        assert "demand" in df.columns
        assert "cost" in df.columns


# ------------------------------------------------------------------ #
# 15. Run method integration
# ------------------------------------------------------------------ #


class TestRunMethod:
    def test_run_returns_summary(self, tmp_path):
        demands_rps = [100.0, 200.0, 100.0]
        trace = _make_minute_trace(demands_rps)
        config = SimConfig(
            mu=100.0, slo_p95=0.3, provisioning_delay_s=0,
            step_s=10, min_instances=1,
            capacity_only=False,
            cooldown_scale_up_s=0, cooldown_scale_down_s=0,
            billing_granularity="per_second", min_billing_s=0,
            price_per_server_hour=0.10,
        )
        sim = Simulator(config)
        policy = StaticPolicy(peak_demand=200.0, mu=100.0)
        csv_path = tmp_path / "run.csv"
        json_path = tmp_path / "run.json"
        summary = sim.run(trace, policy, csv_path=csv_path, json_path=json_path)
        assert summary.total_steps > 0
        assert csv_path.exists()
        assert json_path.exists()
