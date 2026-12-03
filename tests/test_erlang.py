"""Tests for Erlang-B/C implementation against known reference values."""

import pytest

from cqscale.simulation.erlang import erlang_b, erlang_c, p95_response_time


class TestErlangB:
    """Erlang-B blocking probability against published tables."""

    def test_c1_load1(self):
        # B(1, 1.0) = 1 / (1 + 1) = 0.5
        assert abs(erlang_b(1, 1.0) - 0.5) < 1e-6

    def test_c5_load1(self):
        # B(5, 1.0) should be very small (~0.00376)
        result = erlang_b(5, 1.0)
        assert 0.003 < result < 0.005

    def test_c10_load5(self):
        # B(10, 5.0) reference value is ~0.0184
        result = erlang_b(10, 5.0)
        assert 0.015 < result < 0.022

    def test_c0(self):
        # B(0, A) = 1 for any A
        assert erlang_b(0, 5.0) == 1.0

    def test_c50_load40(self):
        # Larger case: should not overflow
        result = erlang_b(50, 40.0)
        assert 0.0 <= result <= 1.0


class TestErlangC:
    """Erlang-C wait probability."""

    def test_overloaded(self):
        # load >= c means wait probability = 1
        assert erlang_c(5, 5.0) == 1.0
        assert erlang_c(5, 10.0) == 1.0

    def test_light_load(self):
        # Very light load: almost no one waits
        result = erlang_c(10, 1.0)
        assert result < 0.01

    def test_moderate_load(self):
        # c=10, A=8 (80% utilisation): meaningful wait probability
        result = erlang_c(10, 8.0)
        assert 0.0 < result < 1.0

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            erlang_c(-1, 1.0)
        with pytest.raises(ValueError):
            erlang_c(5, -1.0)


class TestP95ResponseTime:
    """p95 response time estimation."""

    def test_overloaded_returns_inf(self):
        # 1000 rps with 5 servers at 100 rps each = overloaded
        result = p95_response_time(arrival_rate=600, service_rate=100, c=5)
        assert result == float("inf")

    def test_light_load_fast(self):
        # 10 rps, 100 rps per server, 10 servers = very light
        result = p95_response_time(arrival_rate=10, service_rate=100, c=10)
        # Should be close to 1/mu = 0.01s
        assert result < 0.05

    def test_zero_demand(self):
        result = p95_response_time(arrival_rate=0, service_rate=100, c=5)
        # With zero arrivals, response time is just 1/mu (service time only, no queueing)
        assert result < 0.02  # should be near 1/mu = 0.01

    def test_scales_with_load(self):
        # Higher load -> higher p95 (use loads where queueing is significant)
        low = p95_response_time(arrival_rate=500, service_rate=100, c=10)
        high = p95_response_time(arrival_rate=900, service_rate=100, c=10)
        assert high > low
