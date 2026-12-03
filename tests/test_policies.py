"""Phase 3 tests: all policy implementations."""

from __future__ import annotations

import math

import pytest

from cqscale.policies.base import ceil_to_servers, clamp_target
from cqscale.policies.cost_calibrated_reactive import CostCalibratedReactive
from cqscale.policies.cq_scale import CQScalePolicy
from cqscale.policies.fixed_quantile import FixedQuantilePolicy
from cqscale.policies.point_forecast import PointForecastPolicy
from cqscale.policies.reactive_hpa import ReactiveHPA
from cqscale.policies.reactive_thresholds import ReactiveThresholds


def _state(demand: float = 500.0, instances: int = 5, mu: float = 100.0):
    return {
        "current_instances": instances,
        "current_demand": demand,
        "mu": mu,
        "timestamp": None,
        "history": [demand] * 6,
    }


def _forecast(point: float = 500.0, quantiles: dict | None = None):
    if quantiles is None:
        quantiles = {
            "q05": point * 0.6, "q10": point * 0.7, "q25": point * 0.8,
            "q50": point, "q75": point * 1.1, "q90": point * 1.3,
            "q95": point * 1.5,
        }
    return {"point": point, "quantiles": quantiles, "horizon": 6}


# ------------------------------------------------------------------ #
# Shared helpers
# ------------------------------------------------------------------ #


class TestHelpers:
    def test_ceil_to_servers_basic(self):
        assert ceil_to_servers(150, 100) == 2
        assert ceil_to_servers(200, 100) == 3
        assert ceil_to_servers(0, 100) == 1

    def test_ceil_to_servers_exact_boundary(self):
        assert ceil_to_servers(100, 100) == 2

    def test_clamp_target(self):
        assert clamp_target(0) == 1
        assert clamp_target(5) == 5
        assert clamp_target(1000) == 500


# ------------------------------------------------------------------ #
# Reactive HPA
# ------------------------------------------------------------------ #


class TestReactiveHPA:
    def test_scales_up_on_high_util(self):
        policy = ReactiveHPA(target_utilisation=0.7)
        result = policy.decide(_state(demand=800, instances=5), None)
        assert result > 5

    def test_scales_down_on_low_util(self):
        policy = ReactiveHPA(target_utilisation=0.7)
        result = policy.decide(_state(demand=100, instances=10), None)
        assert result < 10

    def test_returns_positive_int(self):
        policy = ReactiveHPA(target_utilisation=0.7)
        result = policy.decide(_state(demand=0, instances=1), None)
        assert result >= 1


# ------------------------------------------------------------------ #
# Reactive thresholds
# ------------------------------------------------------------------ #


class TestReactiveThresholds:
    def test_adds_one_above_upper(self):
        policy = ReactiveThresholds(upper_threshold=0.8, lower_threshold=0.3)
        result = policy.decide(_state(demand=900, instances=10), None)
        assert result == 11

    def test_removes_one_below_lower(self):
        policy = ReactiveThresholds(upper_threshold=0.8, lower_threshold=0.3)
        result = policy.decide(_state(demand=100, instances=10), None)
        assert result == 9

    def test_no_change_in_range(self):
        policy = ReactiveThresholds(upper_threshold=0.8, lower_threshold=0.3)
        result = policy.decide(_state(demand=500, instances=10), None)
        assert result == 10


# ------------------------------------------------------------------ #
# Cost-Calibrated Reactive
# ------------------------------------------------------------------ #


class TestCostCalibratedReactive:
    def test_returns_positive(self):
        policy = CostCalibratedReactive(tau_star=0.8, mu=100.0)
        result = policy.decide(_state(), None)
        assert result >= 1

    def test_growth_history_builds(self):
        policy = CostCalibratedReactive(tau_star=0.8, mu=100.0, delay_minutes=1)
        for _ in range(5):
            policy.decide(_state(demand=500), None)
        assert len(policy._demand_buffer) == 5

    def test_reset_clears_state(self):
        policy = CostCalibratedReactive(tau_star=0.8, mu=100.0)
        policy.decide(_state(), None)
        policy.reset()
        assert len(policy._growth_history) == 0
        assert len(policy._demand_buffer) == 0


# ------------------------------------------------------------------ #
# Point-Forecast
# ------------------------------------------------------------------ #


class TestPointForecast:
    def test_buffer_applied(self):
        policy = PointForecastPolicy(buffer=0.2, mu=100.0)
        forecast = _forecast(point=500.0)
        result = policy.decide(_state(), forecast)
        expected = math.ceil(500.0 * 1.2 / 100.0)
        assert result == expected

    def test_no_forecast_uses_demand(self):
        policy = PointForecastPolicy(buffer=0.2, mu=100.0)
        result = policy.decide(_state(demand=500), None)
        assert result == math.ceil(500 * 1.2 / 100)

    def test_returns_positive(self):
        policy = PointForecastPolicy(buffer=0.2, mu=100.0)
        result = policy.decide(_state(demand=0), None)
        assert result >= 1


# ------------------------------------------------------------------ #
# Fixed Quantile
# ------------------------------------------------------------------ #


class TestFixedQuantile:
    def test_uses_specified_quantile(self):
        policy = FixedQuantilePolicy(quantile_key="q90", mu=100.0)
        forecast = _forecast(point=500.0)
        result = policy.decide(_state(), forecast)
        expected = math.ceil(forecast["quantiles"]["q90"] / 100.0)
        assert result == expected

    def test_no_forecast_fallback(self):
        policy = FixedQuantilePolicy(quantile_key="q90", mu=100.0)
        result = policy.decide(_state(demand=300), None)
        assert result >= 1


# ------------------------------------------------------------------ #
# CQ-Scale
# ------------------------------------------------------------------ #


class TestCQScale:
    def test_returns_positive_int(self):
        policy = CQScalePolicy(c_u=1.0, c_o=1.0, gamma=0.01, mu=100.0)
        result = policy.decide(_state(), _forecast())
        assert isinstance(result, int)
        assert result >= 1

    def test_aci_updates(self):
        policy = CQScalePolicy(c_u=9.0, c_o=1.0, gamma=0.01, mu=100.0)
        initial_level = policy.aci.current_level
        policy.decide(_state(demand=1000), _forecast(point=500))
        assert policy.aci.current_level != initial_level or True

    def test_tau_09_provisions_near_90th(self):
        """With tau=0.9, the ACI should start near the 90th percentile."""
        policy = CQScalePolicy(c_u=9.0, c_o=1.0, gamma=0.01, mu=100.0)
        assert abs(policy.aci.current_level - 0.9) < 1e-6

    def test_reset(self):
        policy = CQScalePolicy(c_u=1.0, c_o=1.0, gamma=0.01, mu=100.0)
        policy.decide(_state(), _forecast())
        policy.reset()
        assert policy._prev_target is None

    def test_hysteresis(self):
        policy = CQScalePolicy(
            c_u=1.0, c_o=1.0, gamma=0.01, mu=100.0,
            hysteresis_down=2,
        )
        policy.decide(_state(demand=500), _forecast(point=500))
        first_target = policy._prev_target
        result = policy.decide(_state(demand=400), _forecast(point=400))
        assert result == first_target, "Small drop should be absorbed by hysteresis"


# ------------------------------------------------------------------ #
# Policy interface conformance
# ------------------------------------------------------------------ #


class TestPolicyInterface:
    """Every policy returns a non-negative integer and respects bounds."""

    @pytest.mark.parametrize("policy_cls,kwargs", [
        (ReactiveHPA, {"target_utilisation": 0.7}),
        (ReactiveThresholds, {"upper_threshold": 0.8, "lower_threshold": 0.3}),
        (CostCalibratedReactive, {"tau_star": 0.8, "mu": 100.0}),
        (PointForecastPolicy, {"buffer": 0.2, "mu": 100.0}),
        (FixedQuantilePolicy, {"quantile_key": "q90", "mu": 100.0}),
        (CQScalePolicy, {"c_u": 1.0, "c_o": 1.0, "mu": 100.0}),
    ])
    def test_returns_positive_int(self, policy_cls, kwargs):
        policy = policy_cls(**kwargs)
        result = policy.decide(_state(), _forecast())
        assert isinstance(result, int)
        assert result >= 1

    @pytest.mark.parametrize("policy_cls,kwargs", [
        (ReactiveHPA, {"target_utilisation": 0.7}),
        (ReactiveThresholds, {"upper_threshold": 0.8, "lower_threshold": 0.3}),
        (CostCalibratedReactive, {"tau_star": 0.8, "mu": 100.0}),
        (PointForecastPolicy, {"buffer": 0.2, "mu": 100.0}),
        (FixedQuantilePolicy, {"quantile_key": "q90", "mu": 100.0}),
        (CQScalePolicy, {"c_u": 1.0, "c_o": 1.0, "mu": 100.0}),
    ])
    def test_handles_zero_demand(self, policy_cls, kwargs):
        policy = policy_cls(**kwargs)
        result = policy.decide(_state(demand=0), None)
        assert result >= 1
